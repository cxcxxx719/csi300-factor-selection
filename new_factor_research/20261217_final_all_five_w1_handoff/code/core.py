from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
FORMAL = RUN.with_name("20261217_final_historical_replay")
FIRST = RUN.with_name("20261217_15factor_screen")
ROLL = RUN.with_name("20261217_all_five_factor_rotation")
LOCKED_BOOK = RUN.with_name("20261217_all_five_bounded_w1")
DIAG = RUN.with_name("20261217_w1_allocation_diagnosis")
sys.path.insert(0, str(DIAG/"code"))
import diagnose as original
from inputs import KEY, NAMES, SNAPSHOT, QUOTES, csv
from diagnostics import monthly, pair_stats
import portfolio_engine as engine

RESULTS = RUN/"results"
v2 = original.v2
FACTORS = ["RMOM","BP","REV20","CFQ","CFOM"]
MODEL = "final"
POOLS = ["shared_5", "all_15"]
N = 30


@dataclass
class Segment:
    period: str
    tag: str
    signal: pd.DataFrame
    labels: pd.DataFrame
    cal: pd.DataFrame
    marks: pd.DataFrame
    index: pd.DataFrame
    market: object
    weights: pd.DataFrame


def segments():
    weight = pd.read_csv(ROLL/"results/factor_weights.csv",parse_dates=["signal_date"])
    matrix = weight.pivot(index="signal_date",columns="factor",values="weight")[FACTORS].sort_index()
    np.testing.assert_allclose(matrix.sum(axis=1),1.)
    for period,tag,s,label,cal,marks,index in original.data():
        signal=s.loc[s.signal_date.isin(cal.signal_date)].copy()
        signal["H5"]=signal[["BP","RMOM","REV20","CFQ","CFOM"]].mean(axis=1,skipna=False)
        weights=matrix.reindex(cal.signal_date)
        assert weights.notna().all().all()
        coeff=weights.reindex(signal.signal_date)[FACTORS].to_numpy()
        score=(signal[FACTORS].to_numpy()*coeff).sum(axis=1)
        signal["final_score"]=np.where(np.equal(coeff,.2).all(axis=1),signal.H5,score)
        labels=pd.read_parquet((FIRST if tag=="early" else FORMAL)/"data/staging/return_labels.parquet")
        yield Segment(period,tag,signal,labels,cal,marks,index,v2.market(marks,index,signal),weights)


def pool(seg,scope):
    return seg.signal.dropna(subset=FACTORS if scope=="shared_5" else NAMES)


def roster(candidate, score, cal):
    selected=(candidate.sort_values(["signal_date",score,"code"],ascending=[True,False,True])
              .groupby("signal_date",sort=False).head(N).copy())
    selected=selected.rename(columns={score:"score"}).merge(
        cal[["signal_date","execution_date"]],on="signal_date",validate="many_to_one"
    ).sort_values(["signal_date","score","code"],ascending=[True,False,True])
    selected["target_priority"]=selected.groupby("signal_date").cumcount()+1
    assert selected.groupby("signal_date").size().eq(N).all() and len(selected)==N*len(cal)
    return selected


def allocation(selected, method="bounded"):
    rows=[]
    for _,g in selected.groupby("signal_date",sort=True):
        sigma=g.sigma_60
        usable=(sigma.gt(0)&g.valid_returns_60.ge(54)&np.isfinite(sigma)).all()
        w=np.full(N,1/N)
        if method!="W0" and usable:
            raw=1/sigma.to_numpy()
            w=raw/raw.sum()
            if method=="bounded":
                w=original.bounded(w)
        rows.append(g.assign(target_weight=w,position_weight_fallback=not usable and method!="W0"))
    t=pd.concat(rows,ignore_index=True)
    np.testing.assert_allclose(t.groupby("signal_date").target_weight.sum(),1.)
    if method=="bounded":
        assert t.target_weight.between(1/60-1e-12,1/20+1e-12).all()
    return t


def make_schedule(targets):
    return {day:(g.signal_date.iloc[0],{
        row.code:engine.RankedWeight(row.score,row.target_weight) for row in g.itertuples(index=False)
    }) for day,g in targets.groupby("execution_date",sort=True)}


@contextmanager
def book_audit(positions):
    basic=engine.rebalance
    events=[]
    def enhanced(account,mkt,i,signal,ranked,cost,trades,holdings,weighted,lots):
        before=account.units.copy()
        checkpoint=len(trades)
        h0=len(holdings)
        result=basic(account,mkt,i,signal,ranked,cost,trades,holdings,weighted,lots)
        day=mkt.dates[i]
        for t in trades[checkpoint:]:
            j=positions[t["code"]]
            delta=account.units.get(j,0.)-before.get(j,0.)
            if abs(delta)<=1e-15:
                raise AssertionError("Filled trade without position change")
            side="buy" if delta>0 else "sell"
            t.update(side=side,fee_cny=cost[side]*t["notional"],adjusted_units=abs(delta),
                     raw_share_equivalent=t["notional"]/mkt.open_raw[i,j],
                     actual_open=mkt.open_raw[i,j],adjusted_open=mkt.open_adj[i,j])
        for h in holdings[h0:]:
            j=positions[h["code"]]
            units=account.units[j]
            h.update(adjusted_units=units,marked_adjusted_price=account.prices[j],
                     market_value=units*account.prices[j],opening_quote_valid=np.isfinite(mkt.open_adj[i,j]))
        missing=set(ranked)-set(account.units)
        for j in missing:
            events.append(dict(signal_date=signal,execution_date=day,code=mkt.codes[j],
                               event="unfilled_missing_open" if not np.isfinite(mkt.open_adj[i,j]) else "unfilled_available_open"))
        for j in account.units:
            if not np.isfinite(mkt.open_adj[i,j]):
                events.append(dict(signal_date=signal,execution_date=day,code=mkt.codes[j],event="held_frozen_at_open"))
        np.testing.assert_allclose(sum(t["fee_cny"] for t in trades[checkpoint:]),
                                   result["total_cost"],atol=1e-8)
        return result
    engine.rebalance=enhanced
    try:
        yield events
    finally:
        engine.rebalance=basic


def simulate(seg, candidate, targets, *, method="bounded", costs=1., lots=False, detailed=False):
    inputs=make_schedule(targets)
    assert list(inputs)==seg.cal.execution_date.tolist()
    if detailed:
        with book_audit({code:j for j,code in enumerate(seg.market.codes)}) as events:
            raw=engine.simulate(inputs,seg.market,seg.cal.end_execution.iloc[-1],
                                weighted=True,cost_multiplier=costs,lots=lots)
    else:
        raw=engine.simulate(inputs,seg.market,seg.cal.end_execution.iloc[-1],
                            weighted=True,cost_multiplier=costs,lots=lots)
        events=[]
    m,d,t,h,p=map(pd.DataFrame,raw)
    v2.reconcile(m,h,p)
    available=candidate.groupby("signal_date").size()
    m["eligible_stock_count"]=m.signal_date.map(available)
    assert m.start_execution.tolist()==seg.cal.execution_date.tolist() and len(m)==len(seg.cal)
    np.testing.assert_allclose((1+m.portfolio_return).prod(),d.nav.iloc[-1],atol=1e-10)
    book=v2.Book(m,d,targets,available,method)
    return book,t,h,p,pd.DataFrame(events,columns=["signal_date","execution_date","code","event"])


def write_book(seg,scope,name,ret):
    b,t,h,p,events=ret
    stem=f"{seg.tag}__{scope}__{name}"
    paths=[b.monthly,b.daily,b.targets,t,h,p,events]
    for key,d in zip(["monthly","daily","targets","trades","holdings","pnl","events"],paths):
        d.to_parquet(RESULTS/"ledgers"/f"{stem}__{key}.parquet",index=False)
    return b


def open_book(seg,scope,name):
    stem=f"{seg.tag}__{scope}__{name}"
    m,d,t,tr,h,p,e=[
        pd.read_parquet(RESULTS/"ledgers"/f"{stem}__{key}.parquet")
        for key in ("monthly","daily","targets","trades","holdings","pnl","events")
    ]
    return v2.Book(m,d,t,m.set_index("signal_date").eligible_stock_count,name),tr,h,p,e


def comparison_stats(seg,scope,name,b):
    headline=dict(period=seg.period,pool=scope,strategy=name,**v2.metrics(b,b.monthly))
    years=[]
    for y,g in b.monthly.groupby(b.monthly.start_execution.dt.year):
        years.append(dict(period=seg.period,pool=scope,strategy=name,year=y,
                          **v2.metrics(b,g,annualize=len(g)==12)))
    return headline,years


def score_evidence(seg,scope,current):
    p=current.merge(seg.labels[KEY+["close_date_1","close_return_1"]],on=KEY,validate="one_to_one")
    assert p.close_date_1.lt(seg.cal.set_index("signal_date").end_execution.reindex(p.signal_date).to_numpy()).all()
    a,b=monthly(p,"final_score"),monthly(p,"H5")
    assert a.n.equals(b.n)
    ok=a.rank_ic.notna()&b.rank_ic.notna()
    aa,bb=a.loc[ok],b.loc[ok]
    return dict(period=seg.period,pool=scope,**v2.predictive_fields(aa),
                **{f"fixed_{k}":v for k,v in v2.predictive_fields(bb).items()},
                **pair_stats(aa,bb))


def main():
    performance,yearly,pred,coverage,check,marks=[],[],[],[],[],[]
    for seg in segments():
        endpts=pd.DatetimeIndex([*seg.cal.execution_date,seg.cal.end_execution.iloc[-1]],name="date")
        marks.append(seg.index.reindex(endpts)[["total_open","open_source"]].reset_index().assign(period=seg.period))
        for scope in POOLS:
            current=pool(seg,scope)
            pred.append(score_evidence(seg,scope,current))
            member=seg.signal.groupby("signal_date").size()
            valid=current.groupby("signal_date").size()
            coverage.append(pd.DataFrame({"members":member,"eligible_complete":valid}).reset_index().assign(
                period=seg.period,pool=scope
            ))
            for name,score,method in [("final","final_score","bounded"),("rolling_W0","final_score","W0"),
                                      ("rolling_W1","final_score","W1"),("H5_bounded","H5","bounded"),
                                      ("H5_W0","H5","W0")]:
                targets=allocation(roster(current,score,seg.cal),method)
                ret=simulate(seg,current,targets,method=method,detailed=True)
                book=write_book(seg,scope,name,ret)
                a,b=comparison_stats(seg,scope,name,book)
                performance.append(a)
                yearly.extend(b)
                if name=="final":
                    p=LOCKED_BOOK/"results/ledgers"/f"{seg.tag}__{scope}__Independent-IC-All5__W1-bounded__monthly.parquet"
                    former=pd.read_parquet(p)
                    np.testing.assert_allclose(book.monthly.portfolio_return,former.portfolio_return,atol=1e-11,rtol=0)
                    assert book.targets.execution_date.gt(book.targets.signal_date).all()
                    check.append(dict(period=seg.period,pool=scope,stock_months=len(current),
                                      periods=len(book.monthly),target_rows=len(targets),replay_verified=True,
                                      max_month_error=np.max(np.abs(book.monthly.portfolio_return-former.portfolio_return))))
        a,b=comparison_stats(seg,"benchmark","H00300",v2.benchmark_book(seg.index,seg.cal))
        performance.append(a)
        yearly.extend(b)
    csv(pd.DataFrame(performance),RESULTS/"performance.csv")
    csv(pd.DataFrame(yearly),RESULTS/"annual_performance.csv")
    csv(pd.DataFrame(pred),RESULTS/"prediction"/"rolling_vs_static_h5.csv")
    csv(pd.concat(coverage,ignore_index=True),RESULTS/"coverage_by_month.csv")
    csv(pd.DataFrame(check),RESULTS/"ledger_verification.csv")
    csv(pd.concat(marks,ignore_index=True),RESULTS/"benchmark_open_endpoints.csv")
    print("Matched four locked books and replayed same-sample allocation and scoring controls.")


if __name__=="__main__":
    main()

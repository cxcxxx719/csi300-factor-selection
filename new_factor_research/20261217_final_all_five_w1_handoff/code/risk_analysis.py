import numpy as np
import pandas as pd

from core import (RUN,RESULTS,FACTORS,SNAPSHOT,QUOTES,csv,engine,original,open_book,pool,segments,
                  simulate,v2)
from inputs import bad_dates

RISK=RESULTS/"risk"
CAP=RESULTS/"capacity"


def drawdown(g):
    date=pd.DatetimeIndex([g.date.iloc[0],*g.date])
    value=np.r_[1.,g.nav]
    peak=np.maximum.accumulate(value)
    water=value/peak-1.
    low=int(water.argmin())
    start=int(np.flatnonzero(np.isclose(value[:low+1],peak[low],rtol=0,atol=1e-12))[-1])
    out=np.flatnonzero(value[low:]>=peak[low]-1e-12)+low
    end=int(out[0]) if len(out) else len(date)-1
    return dict(peak_date=date[start],trough_date=date[low],recovery_date=date[end] if len(out) else pd.NaT,
                recovered=bool(len(out)),down_trading_days=low-start,down_calendar_days=(date[low]-date[start]).days,
                recovery_trading_days=end-low if len(out) else np.nan,
                recovery_calendar_days=(date[end]-date[low]).days if len(out) else np.nan,
                underwater_calendar_days_or_to_end=(date[end]-date[start]).days,
                underwater_trading_days_or_to_end=end-start,maximum_drawdown=water[low])


def quarter_paths(seg,b,days,name):
    rows=[]
    carry=1.
    for q,g in b.daily.groupby(b.daily.date.dt.to_period("Q"),sort=True):
        expect=days[(days>=q.start_time)&(days<=q.end_time.normalize())]
        complete=(g.date.iloc[0]==expect[0] and g.date.iloc[-1]==expect[-1]
                  and g.date.iloc[-1]!=seg.cal.end_execution.iloc[-1])
        close=g.nav.iloc[-1]
        rows.append(dict(period=seg.period,strategy=name,quarter=str(q),complete=complete,
                         first=g.date.iloc[0],last=g.date.iloc[-1],net=close/carry-1))
        carry=close
    return rows


def risk_summary(seg,b,quarters,name):
    active=b.monthly.portfolio_return-b.monthly.benchmark_return
    r=b.monthly.portfolio_return
    downside=np.sqrt(12*np.mean(np.minimum(r,0)**2))
    worst=b.monthly.loc[r.idxmin()]
    q=min((x for x in quarters if x["complete"]),key=lambda x:x["net"])
    result=dict(period=seg.period,strategy=name,**v2.metrics(b,b.monthly),**drawdown(b.daily),
                worst_month_end=worst.end_execution,worst_month_net=worst.portfolio_return,
                worst_full_quarter=q["quarter"],worst_full_quarter_net=q["net"],
                downside_deviation=downside,sortino=12*r.mean()/downside if downside else np.nan,
                negative_active_months=active.lt(0).sum(),negative_active_fraction=active.lt(0).mean())
    dist=dict(period=seg.period,strategy=name,**{f"p{int(p*100):02}":active.quantile(p)
                                                for p in [0,.05,.25,.5,.75,.95,1.]})
    return result,dist


def regimes(seg,b,states,name):
    m=b.monthly.assign(market_state=b.monthly.signal_date.map(states))
    assert m.market_state.notna().all()
    d=b.daily.set_index("date").nav
    out=[]
    for state,g in m.groupby("market_state",sort=False):
        stitched,episodic=[],[]
        scale=1.
        for x in g.sort_values("start_execution").itertuples(index=False):
            ticks=d.loc[(d.index>=x.start_execution)&(d.index<x.end_execution)]
            path=np.r_[ticks,x.nav_end/engine.INITIAL]/(x.nav_pre/engine.INITIAL)
            stitched.extend(path*scale)
            episodic.append(engine.drawdown(path))
            scale*=1+x.portfolio_return
        out.append(dict(period=seg.period,strategy=name,market_state=state,
                        **engine.monthly_metrics(g.portfolio_return,g.benchmark_return),
                        stitched_conditional_drawdown=engine.drawdown(stitched),worst_single_drawdown=min(episodic)))
    return out


def holdings_details(seg,b,h):
    active=seg.signal.dropna(subset=FACTORS)
    h=h.merge(seg.signal[["code","signal_date",*FACTORS]],on=["code","signal_date"],how="left",validate="one_to_one")
    for factor in FACTORS:
        h[f"weighted_{factor}"] = h.actual_weight * h[factor]
        h[f"coverage_{factor}"] = h.actual_weight.where(h[factor].notna(),0.)
    exposures=[]
    averages=active.groupby("signal_date")[FACTORS].mean()
    for signal,g in h.groupby("signal_date"):
        row=dict(period=seg.period,signal_date=signal)
        for factor in FACTORS:
            row[f"exposure_{factor}"]=g[f"weighted_{factor}"].sum()
            row[f"covered_capital_{factor}"]=g[f"coverage_{factor}"].sum()
            row[f"pool_mean_{factor}"]=averages.at[signal,factor]
            covered=row[f"covered_capital_{factor}"]
            row[f"active_stock_z_{factor}"]=row[f"exposure_{factor}"]/covered-row[f"pool_mean_{factor}"] if covered else np.nan
        exposures.append(row)
    rows=[]
    for execute,g in h.groupby("execution_date",sort=True):
        w=g.actual_weight.sort_values(ascending=False)
        rows.append(dict(period=seg.period,execution_date=execute,stock_count=len(w),max_weight=w.iloc[0],
                         top5_weight=w.iloc[:5].sum(),top10_weight=w.iloc[:10].sum(),
                         stock_weight_std=w.std(ddof=1),stock_normalized_hhi=((w/w.sum())**2).sum(),
                         cash_weight=1-w.sum()))
    return pd.DataFrame(exposures),pd.DataFrame(rows)


def industry(seg,h):
    file=RUN.parents[1]/"output/final_w1_completion/w1_industry_verified_snapshot_holdings.csv"
    known=pd.read_csv(file,parse_dates=["signal_date","published_date"])
    cols=["signal_date","code","industry_code","broad_label","snapshot_reference_period","published_date","source_url"]
    source=known[cols].drop_duplicates()
    selected=h.loc[h.signal_date.isin(source.signal_date)].merge(
        source,on=["signal_date","code"],how="left",validate="one_to_one"
    )
    if selected.empty:
        return selected
    assert selected.loc[selected.published_date.notna(),"published_date"].lt(
        selected.loc[selected.published_date.notna(),"signal_date"]).all()
    return selected.assign(period=seg.period,broad_label=selected.broad_label.fillna("未核验"))


def stock_contribution(seg,b,pnl):
    expected=b.monthly.nav_end.iloc[-1]-engine.INITIAL
    fields=["mark_to_market_pnl","allocated_trading_cost","net_pnl"]
    g=pnl.groupby("code",as_index=False)[fields].sum().sort_values("net_pnl",ascending=False)
    np.testing.assert_allclose(g.net_pnl.sum(),expected,atol=1e-6)
    g["share_of_net"]=g.net_pnl/expected
    positive=g.loc[g.net_pnl.gt(0),"net_pnl"]
    concentration=dict(period=seg.period,net_pnl=float(expected),positive_pnl=positive.sum(),
                       top5_positive_share=positive.iloc[:5].sum()/positive.sum(),
                       top10_positive_share=positive.iloc[:10].sum()/positive.sum())
    return g.assign(period=seg.period),concentration


def capacity(seg,trades,b,days):
    nav=b.monthly.set_index("start_execution").nav_pre
    a=trades.assign(nav_pre=trades.execution_date.map(nav))
    a["trade_weight_nav"]=a.notional/a.nav_pre
    rows=[]
    for code,g in a.groupby("code"):
        first=days[days.get_loc(g.signal_date.min())-19]
        last=g.signal_date.max()
        dates=days[(days>=first)&(days<=last)]
        raw=pd.read_parquet(QUOTES/f"{code}.parquet",columns=["date","amount","tradestatus","volume","low","high"],
                            filters=[("date",">=",first),("date","<=",last)]).set_index("date").reindex(dates)
        avg_px=raw.amount/raw.volume
        valid=raw.tradestatus.eq(1)&raw.amount.gt(0)&raw.volume.gt(0)&avg_px.ge(raw.low*.999)&avg_px.le(raw.high*1.001)
        adv=raw.amount.where(valid).rolling(20,min_periods=15).mean()
        g=g.assign(adv20_asof_signal=adv.reindex(g.signal_date).to_numpy())
        rows.append(g)
    detail=pd.concat(rows,ignore_index=True).assign(period=seg.period)
    q=detail.loc[detail.adv20_asof_signal.gt(0)]
    summary=[]
    for fraction in (.01,.025,.05,.10):
        allowed=fraction*q.adv20_asof_signal
        navcap=allowed/q.trade_weight_nav
        for size in (1e6,1e7,5e7,1e8,2e8):
            desired=size*q.trade_weight_nav
            summary.append(dict(period=seg.period,book_nav_cny=size,adv_fraction=fraction,orders=len(detail),
                                orders_with_adv=len(q),adv_order_coverage=len(q)/len(detail),
                                adv_notional_coverage=q.notional.sum()/detail.notional.sum(),
                                orders_breaching=(desired>allowed).sum(),
                                fraction_orders_breaching=(desired>allowed).mean(),
                                executable_notional_fraction=np.minimum(desired,allowed).sum()/desired.sum(),
                                lowest_order_implied_nav=navcap.min(),p05_order_implied_nav=navcap.quantile(.05)))
    return detail,summary


def run():
    cal=pd.read_csv(SNAPSHOT/"trading_status/calendar.csv",parse_dates=["calendar_date"])
    days=pd.DatetimeIndex(cal.loc[cal.is_trading_day.eq(1),"calendar_date"])
    mkt=pd.read_csv(SNAPSHOT/"index/csi300_index.csv",parse_dates=["date"]).set_index("date").close
    mo=mkt.groupby(mkt.index.to_period("M")).tail(1)
    tr=mo.pct_change(6,fill_method=None)
    state=pd.Series(np.select([tr.ge(.1),tr.le(-.1),tr.notna()],["上涨","下跌","震荡"],default="历史不足"),index=tr.index)
    risks,dist,quarters,markets,expo,conc,industries,contrib,stock_top,cost,cap,orders=[],[],[],[],[],[],[],[],[],[],[],[]
    for seg in segments():
        book,trades,h,pnl,_=open_book(seg,"shared_5","final")
        w0,*_=open_book(seg,"shared_5","rolling_W0")
        for name,b in [("final",book),("rolling_W0",w0)]:
            q=quarter_paths(seg,b,days,name)
            rr,rd=risk_summary(seg,b,q,name)
            risks.append(rr)
            dist.append(rd)
            quarters.extend(q)
            markets.extend(regimes(seg,b,state,name))
        e,c=holdings_details(seg,book,h)
        expo.append(e)
        conc.append(c)
        industries.append(industry(seg,h))
        t,tc=stock_contribution(seg,book,pnl)
        contrib.append(t)
        stock_top.append(tc)
        a,b=capacity(seg,trades,book,days)
        orders.append(a)
        cap.extend(b)
        candidate=pool(seg,"shared_5")
        for multiplier in [1.,1.5,2.]:
            x=book if multiplier==1. else simulate(seg,candidate,book.targets,costs=multiplier)[0]
            cost.append(dict(period=seg.period,scenario="cost",cost_multiplier=multiplier,
                            buy_fee=.0013*multiplier,sell_fee=.0023*multiplier,**v2.metrics(x,x.monthly)))
        x=simulate(seg,candidate,book.targets,lots=True,detailed=True)
        for label,part in zip(("monthly","daily","trades","holdings"),(x[0].monthly,x[0].daily,x[1],x[2])):
            part.to_parquet(RESULTS/"ledgers"/f"{seg.tag}__shared_5__boardlot__{label}.parquet",index=False)
        cost.append(dict(period=seg.period,scenario="100_share_lots",cost_multiplier=1.,
                        buy_fee=.0013,sell_fee=.0023,**v2.metrics(x[0],x[0].monthly)))
    for name,table in [("risk_summary",risks),("active_return_distribution",dist),("quarters",quarters),
                       ("market_regimes",markets),("stock_concentration_contribution",stock_top),
                       ("trading_cost_and_round_lot",cost)]:
        csv(pd.DataFrame(table),RISK/f"{name}.csv")
    for name,data in [("factor_exposure",expo),("holdings_concentration",conc),("industry_verified_snapshot",industries),
                      ("stock_contribution",contrib)]:
        csv(pd.concat(data,ignore_index=True),RISK/f"{name}.csv")
    csv(pd.concat(orders,ignore_index=True),CAP/"adv20_order_inputs.csv")
    csv(pd.DataFrame(cap),CAP/"participation_scenarios.csv")
    print("Risk events, conditional markets, actual exposures, transaction stresses, round lots and ADV20 validated.")


if __name__=="__main__":
    run()

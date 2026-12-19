from hashlib import blake2b
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from core import (FACTORS,KEY,RESULTS,allocation,csv,engine,make_schedule,monthly,open_book,
                  pair_stats,pool,roster,segments,simulate,v2)
from diagnostics import mean_test

OUT=RESULTS/"attribution"


def subset_id(subset):
    return "+".join(f for f in FACTORS if f in subset) or "empty"


def subset_score(seg, current, subset):
    if len(subset)==len(FACTORS):
        return current.assign(subset_score=current.final_score)
    cols=[f for f in FACTORS if f in subset]
    w=seg.weights[cols]
    w=w.div(w.sum(axis=1),axis=0).reindex(current.signal_date).to_numpy()
    return current.assign(subset_score=(current[cols].to_numpy()*w).sum(axis=1))


def empty_score(current, seed):
    ranks={code:int.from_bytes(blake2b(f"five-factor-empty-v1/{seed}/{code}".encode("ascii"),
                                     digest_size=8).digest(),"big")>>11 for code in current.code.unique()}
    return current.assign(subset_score=current.code.map(ranks))


def performance(seg,current,score,main,subset,seed=-1):
    target=allocation(roster(score,"subset_score",seg.cal))
    raw=engine.simulate(make_schedule(target),seg.market,seg.cal.end_execution.iloc[-1],weighted=True)
    m,d,t,h,p=map(pd.DataFrame,raw)
    v2.reconcile(m,h,p)
    assert m.start_execution.tolist()==seg.cal.execution_date.tolist()
    if len(subset)==len(FACTORS):
        pd.testing.assert_frame_equal(main.targets[["signal_date","code"]],target[["signal_date","code"]])
        np.testing.assert_allclose(main.targets.target_weight,target.target_weight,atol=1e-12,rtol=0.)
        np.testing.assert_allclose(main.monthly.portfolio_return,m.portfolio_return,atol=1e-11,rtol=0.)
        np.testing.assert_allclose(main.daily.nav,d.nav,atol=1e-11,rtol=0.)
        expected_trades=pd.read_parquet(RESULTS/"ledgers"/f"{seg.tag}__shared_5__final__trades.parquet")
        pd.testing.assert_frame_equal(expected_trades[t.columns].reset_index(drop=True),t.reset_index(drop=True))
    b=v2.Book(m,d,target,current.groupby("signal_date").size(),"bounded")
    a=v2.metrics(b,m)
    return dict(period=seg.period,subset=subset_id(subset),factors=len(subset),seed=seed,**a),m


def shapley(seg,main):
    current=pool(seg,"shared_5")
    rows,months,ablations,edge,capital,seed_sensitivity=[],[],[],[],[],[]
    n=len(FACTORS)
    all_sets=[frozenset(s) for count in range(1,n+1) for s in combinations(FACTORS,count)]
    p=current.merge(seg.labels[KEY+["close_return_1"]],on=KEY,validate="one_to_one")
    full_rank=monthly(p,"final_score")
    by_subset={}
    for subset in all_sets:
        score=subset_score(seg,current,subset)
        row,month=performance(seg,current,score,main,subset)
        by_subset[subset]=(row,month)
        rows.append(row)
        months.append(month[["signal_date","portfolio_return","total_cost"]].assign(
            period=seg.period,subset=row["subset"],seed=-1
        ))
        if len(subset)==n-1:
            omit=next(iter(set(FACTORS)-subset))
            eco=main.monthly.portfolio_return-month.portfolio_return
            test=mean_test(eco.set_axis(month.start_execution))
            less=monthly(p.merge(score[KEY+["subset_score"]],on=KEY,validate="one_to_one"),"subset_score")
            ok=full_rank.rank_ic.notna()&less.rank_ic.notna()
            d=pair_stats(full_rank.loc[ok],less.loc[ok])
            ablations.append(dict(period=seg.period,removed_factor=omit,subset=subset_id(subset),
                                  **{f"omit_{k}":row[k] for k in (
                                      "annual_return","cumulative_return","information_ratio","max_drawdown",
                                      "annual_one_way_turnover","fees_cny")},
                                  **{f"monthly_delta_net_{k}":v for k,v in test.items()},**d))
    base=[]
    for seed in range(64):
        score=empty_score(current,seed)
        row,month=performance(seg,current,score,main,frozenset(),seed=seed)
        base.append(row)
        rows.append(row)
        months.append(month[["signal_date","portfolio_return","total_cost"]].assign(
            period=seg.period,subset="empty",seed=seed
        ))
    metrics=["annual_return","cumulative_return"]
    empty_mean={k:np.mean([x[k] for x in base]) for k in metrics}
    full=by_subset[frozenset(FACTORS)][0]
    for a in ablations:
        for k in ("annual_return","cumulative_return","information_ratio","max_drawdown",
                  "annual_one_way_turnover","fees_cny"):
            a[f"full_{k}"]=full[k]
            a[f"full_minus_omit_{k}"]=full[k]-a[f"omit_{k}"]
    for metric in metrics:
        value={s:v[0][metric] for s,v in by_subset.items()}
        value[frozenset()]=empty_mean[metric]
        contributions={}
        for factor in FACTORS:
            total=0.
            for s in [x for x in value if factor not in x]:
                size=len(s)
                q=factorial(size)*factorial(n-size-1)/factorial(n)
                successor=s|{factor}
                delta=value[successor]-value[s]
                total+=q*delta
                edge.append(dict(period=seg.period,metric=metric,factor=factor,prior=subset_id(s),
                                 successor=subset_id(successor),weight=q,marginal=delta))
            contributions[factor]=total
            capital.append(dict(period=seg.period,metric=metric,factor=factor,shapley=total,
                                empty_mean=empty_mean[metric],full=full[metric],
                                full_minus_empty=full[metric]-empty_mean[metric]))

            for row in base:
                seed_sensitivity.append(dict(period=seg.period,metric=metric,factor=factor,seed=row["seed"],
                                             shapley=total+(empty_mean[metric]-row[metric])/n))
        np.testing.assert_allclose(sum(contributions.values()),full[metric]-empty_mean[metric],atol=1e-11)
    return rows,pd.concat(months,ignore_index=True),ablations,edge,capital,seed_sensitivity


def regress(seg):
    active=pool(seg,"shared_5")
    labels=seg.labels[KEY+["start_execution","end_execution","open_return","open_label_reason"]]
    train=active.merge(labels,on=KEY,validate="one_to_one").merge(
        seg.cal,on="signal_date",validate="many_to_one",suffixes=("","_calendar"))
    assert train.start_execution.equals(train.execution_date)
    assert train.end_execution.equals(train.end_execution_calendar)
    coef,diag,fits=[],[],[]
    for day,g in train.groupby("signal_date",sort=True):
        valid=g.dropna(subset="open_return")
        design=sm.add_constant(valid[FACTORS],has_constant="add")
        rank=np.linalg.matrix_rank(design)
        col=dict(period=seg.period,signal_date=day,n=len(valid),eligible_stock_months=len(g),
                 missing_label=len(g)-len(valid),design_rank=rank)
        if rank!=len(FACTORS)+1 or len(valid)<=len(FACTORS)+1:
            raise AssertionError(f"{day} cross sectional fit rank {rank} at sample size {len(valid)}")
        fit=sm.OLS(valid.open_return,design).fit(cov_type="HC3",use_t=True)
        coef.extend(dict(**col,term=k,coefficient=fit.params[k],hc3_se=fit.bse[k],
                         hc3_t=fit.tvalues[k],hc3_p=fit.pvalues[k]) for k in design)
        cor=valid[FACTORS].corr()
        diag.append(dict(**col,r_squared=fit.rsquared,adjusted_r_squared=fit.rsquared_adj,
                         condition_number=np.linalg.cond(design),
                         **{f"VIF_{f}":variance_inflation_factor(design.to_numpy(),i)
                            for i,f in enumerate(FACTORS,1)},
                         **{f"corr_{a}_{b}":cor.at[a,b] for a,b in combinations(FACTORS,2)}))
        fits.append(valid[KEY+["open_return",*FACTORS]].assign(residual=fit.resid))
    return pd.DataFrame(coef),pd.DataFrame(diag),pd.concat(fits,ignore_index=True)


def kappa(x):
    return np.divide(np.log1p(x),x,out=np.ones_like(x,dtype=float),where=x!=0.)


def actual_attribution(seg, main, h, p, coefs, fits):
    cols=["code","start_execution","mark_to_market_pnl"]
    held=h.merge(fits,on=KEY,how="left",validate="one_to_one").merge(
        p[cols].rename(columns={"start_execution":"execution_date"}),on=["code","execution_date"],
        how="left",validate="one_to_one")
    held["mark_to_market_pnl"]=held.mark_to_market_pnl.fillna(0.)
    held["label_pnl_gap"]=held.market_value*held.open_return-held.mark_to_market_pnl
    held["regression_covered"]=held.residual.notna()&held.label_pnl_gap.abs().le(.00001)
    held["period"]=seg.period
    nonzero=p.loc[p.mark_to_market_pnl.ne(0),["code","start_execution"]].rename(
        columns={"start_execution":"execution_date"})
    assert nonzero.merge(held[["code","execution_date"]],on=["code","execution_date"]).shape[0]==len(nonzero)
    coeff=coefs.pivot(index="signal_date",columns="term",values="coefficient")
    g=p.groupby("start_execution").mark_to_market_pnl.sum()
    rows=[]
    for r in main.monthly.itertuples(index=False):
        allh=held.loc[held.execution_date.eq(r.start_execution)]
        x=allh.loc[allh.regression_covered]
        missing=allh.loc[~allh.regression_covered]
        w=x.actual_weight
        beta=coeff.loc[r.signal_date]
        gross={key:beta[key]*(x[key]*w).sum() for key in FACTORS}
        gross.update(intercept=beta["const"]*w.sum(),residual=(x.residual*w).sum(),
                     uncovered=missing.mark_to_market_pnl.sum()/r.nav_after,cash=0.)
        net={k:v*r.nav_after/r.nav_pre for k,v in gross.items()}
        net["trading_cost"]=-r.total_cost/r.nav_pre
        gross_actual=g.at[r.start_execution]/r.nav_after
        a=sum(gross.values())-gross_actual
        b=sum(net.values())-r.portfolio_return
        rows.append(dict(period=seg.period,signal_date=r.signal_date,start_execution=r.start_execution,
                         end_execution=r.end_execution,book_gross=gross_actual,book_net=r.portfolio_return,
                         abs_gross_error=abs(a),abs_net_error=abs(b),cash_weight=r.cash_ratio,
                         covered_weight=w.sum(),covered_equity_fraction=w.sum()/allh.actual_weight.sum(),
                         covered_stock_months=len(x),uncovered_stock_months=len(missing),
                         uncovered_pnl_cny=missing.mark_to_market_pnl.sum(),
                         **{f"{k}_gross":v for k,v in gross.items()},
                         **{f"{k}_net":v for k,v in net.items()}))
    monthly=pd.DataFrame(rows)
    assert monthly.abs_gross_error.max()<1e-9 and monthly.abs_net_error.max()<1e-9
    parts=[*FACTORS,"intercept","residual","uncovered","cash","trading_cost"]
    cagr, path, reconciliation=[],[],[]
    for measure,factors in [("gross",parts[:-1]),("net",parts)]:
        r=monthly[f"book_{measure}"].to_numpy()
        values=monthly[[f"{k}_{measure}" for k in factors]].to_numpy()
        total=np.expm1(np.cumsum(np.log1p(r)))
        linked=np.cumsum(values*kappa(r)[:,None],axis=0)/kappa(total)[:,None]
        np.testing.assert_allclose(linked.sum(axis=1),total,atol=1e-10)
        annual=np.expm1(np.log1p(total[-1])*12/len(r))
        for j,k in enumerate(factors):
            cagr.append(dict(period=seg.period,measure=measure,component=k,
                             annual_arithmetic=values[:,j].mean()*12,
                             linked_cumulative=linked[-1,j],
                             annual_geometric=linked[-1,j]*(annual/total[-1] if total[-1]!=0 else 12/len(r))))
        out=monthly[["period","signal_date","end_execution"]].assign(measure=measure,total=total)
        for j,k in enumerate(factors):
            out[k]=linked[:,j]
        path.append(out)
        reconciliation.append(dict(period=seg.period,measure=measure,linked_total=linked[-1].sum(),
                                   book_total=total[-1],max_monthly_error=monthly[f"abs_{measure}_error"].max(),
                                   mean_covered_equity=monthly.covered_equity_fraction.mean(),
                                   min_covered_equity=monthly.covered_equity_fraction.min(),
                                   uncovered_stock_months=monthly.uncovered_stock_months.sum()))
    return monthly,held,pd.DataFrame(cagr),pd.concat(path,ignore_index=True),pd.DataFrame(reconciliation)


def run():
    result={name:[] for name in [
        "coalitions","coalition_monthly","leave_one","shapley_edges","shapley","shapley_seed_sensitivity",
        "ols_monthly_coefficients","ols_diagnostics","ols_hac","carino_monthly","carino_holding_detail",
        "carino_summary","carino_path","carino_reconciliation"
    ]}
    for seg in segments():
        main,_,hold,pnl,_=open_book(seg,"shared_5","final")
        for name,x in zip(list(result)[:6],shapley(seg,main)):
            result[name].append(pd.DataFrame(x))
        c,d,f=regress(seg)
        result["ols_monthly_coefficients"].append(c)
        result["ols_diagnostics"].append(d)
        hac=[]
        for term,g in c.groupby("term",sort=False):
            s=mean_test(g.set_index("signal_date").coefficient)
            hac.append(dict(period=seg.period,term=term,observations=len(g),
                            annual_arithmetic=12*s["mean"],**s))
        result["ols_hac"].append(pd.DataFrame(hac))
        for name,x in zip(list(result)[9:],actual_attribution(seg,main,hold,pnl,c,f)):
            result[name].append(x)
        print(f"{seg.period} finished 31 nonempty + 64 cash-free random baskets and monthly OLS/Carino.",flush=True)
    for name,parts in result.items():
        table=pd.concat(parts,ignore_index=True)
        if name in ["carino_holding_detail","coalition_monthly"]:
            table.to_parquet(OUT/f"{name}.parquet",index=False)
        else:
            csv(table,OUT/f"{name}.csv")


if __name__=="__main__":
    run()

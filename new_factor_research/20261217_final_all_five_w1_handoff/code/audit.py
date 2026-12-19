import numpy as np
import pandas as pd

from core import FIRST,FORMAL,FACTORS,KEY,RESULTS,ROLL,SNAPSHOT,QUOTES,csv,segments,open_book
from inputs import bad_dates,financial,old

AUDIT=RESULTS/"prediction"


def stock_validation(seg, raw):
    asof=[c for c in raw if c.endswith(("_pubDate","_pub"))]
    assert (raw[asof].isna() | raw[asof].lt(raw.signal_date,axis=0)).to_numpy().all()
    for pub in asof:
        stat=pub.replace("_pubDate","_statDate") if pub.endswith("_pubDate") else pub.replace("_pub","_stat")
        if stat in raw:
            assert (raw[stat].isna() | raw[pub].ge(raw[stat])).all()
    # Re-link the immutable financial tables using only records whose publication predates the signal.
    basics=raw[KEY+["close"]].reset_index(drop=True)
    pf=old.financial_factors(old.financial_candidates(basics.copy()))
    pf=financial(pf)
    for c in ["pbMRQ","bp","cash_quality","CFOToNP_pubDate","cash_same_report_profit_pubDate",
              "cash_latest_report_profit_pubDate","cfom","CFOToOR_pub"]:
        pd.testing.assert_series_equal(raw[c].reset_index(drop=True),pf[c],check_dtype=False,rtol=1e-10)
    hist=old.membership_intervals(SNAPSHOT)
    for date,g in raw.groupby("signal_date"):
        expected=hist.loc[hist.start_date.le(date)&(hist.end_date.isna()|hist.end_date.gt(date)),"ts_code"]
        assert len(g)==len(expected)==300 and set(expected)==set(g.code)
    assert not raw.duplicated(KEY).any()
    eligibility=raw.is_st.eq(0)&raw.listed_days.ge(120)&raw.signal_trade
    assert eligibility.equals(raw.eligible)
    for factor,col in [("BP","bp"),("CFQ","cash_quality"),("CFOM","cfom"),
                       ("RMOM","residual_mom"),("REV20","rev20")]:
        np.testing.assert_allclose(raw[factor],old.standardize(raw[col].where(raw.eligible),raw.signal_date),
                                   rtol=1e-8,atol=1e-10)


def price_validation(raw):
    trade_cal=pd.read_csv(SNAPSHOT/"trading_status/calendar.csv",parse_dates=["calendar_date"])
    days=pd.DatetimeIndex(trade_cal.loc[trade_cal.is_trading_day.eq(1),"calendar_date"])
    days=days[days<=raw.signal_date.max()]
    months=days.to_period("M")
    ends=pd.Series(days,index=months).groupby(level=0).last()
    index=pd.read_csv(SNAPSHOT/"index/csi300_index.csv",parse_dates=["date"]).set_index("date")["close"]
    market=index.reindex(ends.to_numpy()).set_axis(ends.index).pct_change(fill_method=None)
    flags=bad_dates()
    rows=[]
    for code,t in raw.groupby("code"):
        q=pd.read_parquet(QUOTES/f"{code}.parquet",
                          columns=["date","close","adj_factor","volume","tradestatus"],
                          filters=[("date","<=",days.max())]).set_index("date").reindex(days)
        px=(q.close*q.adj_factor).where(q.close.gt(0)&q.adj_factor.gt(0)&np.isfinite(q.close*q.adj_factor))
        trading=q.tradestatus.eq(1)&q.volume.gt(0)
        bad=pd.Series(days.isin(flags.get(code,())),index=days)
        rr=px.pct_change(fill_method=None).where(trading & ~bad)
        sigma=rr.rolling(60,min_periods=54).std(ddof=1)
        count=rr.rolling(60,min_periods=1).count()
        turnpx=px.where(trading)
        rev=-(turnpx/turnpx.shift(20)-1)
        rev=rev.where(px.notna().rolling(21,min_periods=21).sum().eq(21)
                      & bad.rolling(20,min_periods=20).sum().eq(0))
        month_px=turnpx.reindex(ends.to_numpy()).set_axis(ends.index)
        stock=month_px.pct_change(fill_method=None).where(~bad.groupby(months).any().reindex(ends.index,fill_value=False))
        residual=old.residual_out_of_sample(stock,market).shift(2).rolling(11,min_periods=11)
        rmom=residual.sum()/residual.std(ddof=1).where(residual.std(ddof=1).gt(0))
        sig=pd.DatetimeIndex(t.signal_date)
        np.testing.assert_allclose(count.reindex(sig),t.valid_returns_60,rtol=0,atol=0)
        np.testing.assert_allclose(sigma.reindex(sig),t.sigma_60,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(rev.reindex(sig),t.rev20,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(rmom.reindex(sig.to_period("M")),t.residual_mom,rtol=1e-8,atol=1e-10)
        rows.append(pd.DataFrame({
            "code":code,"signal_date":sig,"RMOM_latest_return_endpoint":ends.reindex(sig.to_period("M")-2).to_numpy(),
            "REV20_latest_close":sig,"W1_latest_close":sig,"W1_return_observations":count.reindex(sig).to_numpy()
        }))
    return pd.concat(rows,ignore_index=True)


def training_validation():
    w=pd.read_csv(ROLL/"results/factor_weights.csv",parse_dates=["signal_date","decision_signal","latest_label"])
    training=pd.read_csv(ROLL/"results/rolling_training_months.csv",
                         parse_dates=["signal_date","decision_signal","realized"])
    history=pd.read_csv(ROLL/"results/marginal_rank_ic_history.csv",parse_dates=["signal_date","realized"])
    labels=pd.concat([pd.read_parquet(path,columns=KEY+["close_date_1"])
                     for path in (FIRST/"data/staging/return_labels.parquet",
                                  FORMAL/"data/staging/return_labels.parquet")],ignore_index=True)
    by_signal=labels.dropna(subset="close_date_1").groupby("signal_date").close_date_1
    assert by_signal.nunique().eq(1).all()
    assert training.realized.equals(training.signal_date.map(by_signal.first()))
    assert training.realized.lt(training.decision_signal).all()
    assert (w.latest_label.isna()|w.latest_label.lt(w.signal_date)).all()
    assert (w.decision_signal.isna()|w.decision_signal.le(w.signal_date)).all()
    for day,a in w.loc[w.signal_date.eq(w.decision_signal)].groupby("signal_date"):
        counts=[]
        for factor in FACTORS:
            history_factor=history.loc[history.factor.eq(factor)].sort_values("signal_date")
            h=history_factor.loc[history_factor.realized.lt(day)].tail(12)
            recorded=training.loc[training.factor.eq(factor)&training.decision_signal.eq(day)]
            np.testing.assert_allclose(h.relative_ic, recorded.relative_ic,rtol=0,atol=1e-12)
            p,n=h.relative_ic.gt(0).sum(),h.relative_ic.lt(0).sum()
            mu=h.relative_ic.mean()
            counts.append(int(len(h)==12 and p>=8 and mu>0)-int(len(h)==12 and n>=8 and mu<0))
        votes=np.asarray(counts)
        np.testing.assert_allclose(a.set_index("factor").loc[FACTORS,"weight"],.2+(votes-votes.mean())*5/96)
    for start,a in w.dropna(subset="decision_signal").groupby(["decision_signal","factor"]):
        assert a.weight.nunique()==1
    csv(w,AUDIT/"locked_factor_weights.csv")
    return len(training)


def masked_event_timing():
    rows=[]
    for code,dates in bad_dates().items():
        p=pd.read_parquet(QUOTES/f"{code}.parquet",columns=["date","adj_factor"]).sort_values("date")

        p["previous_change"]=p.adj_factor.pct_change().shift(1)
        p["same_day_change"]=p.adj_factor.pct_change()
        selected=p.loc[p.date.isin(dates)].copy()
        assert len(selected)==len(dates)
        selected["causal_marker"]=np.select(
            [selected.same_day_change.lt(0),
             selected.previous_change.lt(0)&selected.same_day_change.gt(0)],
            ["decline_known_on_boundary","reversal_after_prior_day_decline"],default="unverified"
        )
        assert selected.causal_marker.ne("unverified").all()
        rows.append(selected.assign(code=code))
    csv(pd.concat(rows,ignore_index=True),AUDIT/"adjustment_boundary_time_audit.csv")


def main():
    training=training_validation()
    masked_event_timing()
    rows=[]
    fields=["code","signal_date","eligible","pbMRQ","CFOToNP_pubDate","cash_same_report_profit_pubDate",
            "cash_latest_report_profit_pubDate","CFOToOR_pub"]
    for seg in segments():
        root=FIRST if seg.tag=="early" else FORMAL
        raw=pd.read_parquet(root/"data/staging/signal_panel.parquet")
        raw=raw.loc[raw.signal_date.isin(seg.cal.signal_date)].reset_index(drop=True)
        stock_validation(seg,raw)
        dates=price_validation(raw)
        audit=raw[fields].merge(dates,on=KEY,validate="one_to_one")
        audit["BP_source_date"]=audit.signal_date.where(audit.pbMRQ.notna())
        assert audit.RMOM_latest_return_endpoint.lt(audit.signal_date).all()
        auditing=seg.cal.merge(audit,on="signal_date",validate="one_to_many")
        assert auditing.execution_date.gt(auditing.signal_date).all()
        auditing.to_parquet(AUDIT/f"{seg.tag}_stock_month_availability.parquet",index=False)
        for scope in ("shared_5","all_15"):
            book,*_=open_book(seg,scope,"final")
            assert book.targets.execution_date.gt(book.targets.signal_date).all()
            assert book.targets.merge(raw[KEY],on=KEY,validate="one_to_one").shape[0]==len(book.targets)
        rows.append(dict(period=seg.period,verified_stock_months=len(raw),verified_signals=len(seg.cal),
                         violations=0,training_links_verified=training))
    csv(pd.DataFrame(rows),AUDIT/"time_integrity_summary.csv")
    print("Verified exact financial relinks, historical membership, every chosen price and W1 window, all quarter training labels and signal/entry dates.")


if __name__=="__main__":
    main()

import json
from pathlib import Path
import numpy as np
import pandas as pd
from source_membership import membership_intervals

ROOT=Path(__file__).resolve().parents[1]/"data"/"snapshot"
FIN=ROOT/"financial_data/unified_download/results"
CFG=json.loads(Path(__file__).with_name("factor_parameters.json").read_text(encoding="utf8"))
START,DEV_END,END=(pd.Period(CFG[k],"M") for k in ("start","development_end","validation_end"))
COLS={name:name for name in ("bp","roe","residual_mom","cash_quality","low_vol","mom","earnings_growth","amihud")}

def canonical_codes(symbol):
    return symbol.str[3:]+"."+symbol.str[:2].str.upper()

def with_bp(panel):
    pb=pd.read_csv(FIN/"pb_raw.csv",usecols=["canonical_code","date","pbMRQ"],parse_dates=["date"])
    return panel.merge(pb.rename(columns={"canonical_code":"code","date":"signal_date"}),
        on=["code","signal_date"],how="left",validate="one_to_one")

def financial_candidates(panel):
    keys=panel[["code","signal_date"]].assign(row=np.arange(len(panel)))
    panel=with_bp(panel)
    for f,k in (("profit","roeAvg"),("cash_flow","CFOToNP"),("growth","YOYPNI")):
        records=pd.read_csv(FIN/f"{f}_raw.csv",usecols=["canonical_code","pubDate","statDate",k],parse_dates=["pubDate","statDate"])
        records[k]=pd.to_numeric(records[k],errors="coerce")
        join=keys.merge(records.rename(columns={"canonical_code":"code"}),on="code",how="inner")
        join=join.loc[join.pubDate.ge(join.statDate)&join.pubDate.lt(join.signal_date)&join.statDate.le(join.signal_date)]
        ordered=join.sort_values(["row","statDate","pubDate"],ascending=[True,False,False],kind="stable")
        if f=="cash_flow":
            panel["cash_latest_public_report_date"]=ordered.drop_duplicates("row").set_index("row").statDate
        x=ordered.loc[np.isfinite(ordered[k])].drop_duplicates("row").set_index("row")
        panel[k+"_candidate"]=x[k]
        panel[[k+"_statDate",k+"_pubDate"]]=x[["statDate","pubDate"]]
    return panel

def load_base():
    cal = pd.read_csv(ROOT / "trading_status/calendar.csv", parse_dates=["calendar_date"])
    days = pd.DatetimeIndex(cal.loc[cal.is_trading_day.eq(1), "calendar_date"])
    days = days[days.to_period("M") <= END]
    ends = pd.Series(days, index=days.to_period("M")).groupby(level=0).last()
    hist = membership_intervals(ROOT)
    members = []
    for month, date in ends.loc[START:END].items():
        active = hist[hist.start_date.le(date) & (hist.end_date.isna() | hist.end_date.gt(date))]
        assert len(active) == active.ts_code.nunique() == 300, (date, len(active))
        members.append(active[["ts_code"]].rename(columns={"ts_code":"code"}).assign(signal_date=date, month=str(month)))
    panel = pd.concat(members, ignore_index=True)
    panel = financial_candidates(panel)
    securities = pd.read_csv(ROOT / "trading_status/security_master.csv", dtype={"code": str}, parse_dates=["ipoDate"])
    securities["code"]=canonical_codes(securities.code)
    panel = panel.merge(securities[["code", "ipoDate"]], on="code", how="left", validate="many_to_one")
    panel["listed_days"] = (panel.signal_date - panel.ipoDate).dt.days
    panel["split"] = np.where(panel.month <= str(DEV_END), "development", "validation")
    index = pd.read_csv(ROOT / "index/csi300_index.csv", parse_dates=["date"]).set_index("date").close.sort_index().loc[:days.max()]
    assert index.index.is_unique and (index > 0).all()
    market = pd.DataFrame({"market_close": index.reindex(ends.to_numpy()).to_numpy()}, index=ends.index)
    market["market_return"] = market.market_close.pct_change(fill_method=None)
    return panel, days, ends, market

def financial_factors(panel):
    panel["bp"] = 1 / panel.pbMRQ.where(panel.pbMRQ.gt(0) & np.isfinite(panel.pbMRQ))
    panel["roe"] = panel.roeAvg_candidate.where(np.isfinite(panel.roeAvg_candidate))
    panel["earnings_growth"] = panel.YOYPNI_candidate.where(np.isfinite(panel.YOYPNI_candidate))
    profits = pd.read_csv(FIN / "profit_raw.csv", usecols=["canonical_code", "pubDate", "statDate", "netProfit",
                                                            "request_api_code", "retrieved_at"])
    for col in ("pubDate","statDate"):
        profits[col]=pd.to_datetime(profits[col],errors="coerce")
    profits = profits[profits.pubDate.lt(panel.signal_date.max()) & profits.pubDate.ge(profits.statDate)]
    profits = profits.rename(columns={"canonical_code": "code"}).dropna(subset=["pubDate", "statDate"])
    for field, date_column in [
        ("cash_same_report_profit", "CFOToNP_statDate"),
        ("cash_latest_report_profit", "cash_latest_public_report_date"),
    ]:
        matched = panel[["code", "signal_date", date_column]].copy()
        matched["_row"] = matched.index
        matched["quarter"] = pd.to_datetime(matched[date_column]).dt.to_period("Q")
        records = profits.assign(quarter=profits.statDate.dt.to_period("Q"))
        merged = matched.dropna(subset=["quarter"]).merge(records, on=["code", "quarter"], how="inner")
        known = merged[merged.pubDate.lt(merged.signal_date)].sort_values(["pubDate", "retrieved_at"])
        conflicts = known.groupby(["_row", "pubDate"]).netProfit.transform("nunique").gt(1)
        known.loc[conflicts, "netProfit"] = np.nan
        chosen = known.drop_duplicates("_row", keep="last").set_index("_row")
        panel[field] = chosen.netProfit
        panel[field + "_pubDate"] = chosen.pubDate
        panel[field + "_statDate"] = chosen.statDate
    latest_profit = panel.cash_latest_report_profit
    same_profit = panel.cash_same_report_profit
    cash = panel.CFOToNP_candidate
    panel["cash_quality"]=cash.where(~latest_profit.le(0)&same_profit.gt(0)&np.isfinite(cash)&np.isfinite(same_profit))
    for col in [c for c in panel if c.endswith("_pubDate")]:
        assert (panel[col].isna() | panel[col].lt(panel.signal_date)).all(), col
    return panel

def residual_out_of_sample(stock, market):
    observed_market = market.where(stock.notna())
    rolling_x = observed_market.shift(1).rolling(36, min_periods=36)
    lag_y = stock.where(market.notna()).shift(1)
    beta = rolling_x.cov(lag_y) / rolling_x.var().where(rolling_x.var().gt(0))
    alpha = lag_y.rolling(36, min_periods=36).mean() - beta * rolling_x.mean()
    residual = stock - alpha - beta * market
    return residual.where(np.isfinite(residual))

def crosses(event_days, left, right):
    event_dates = event_days.index[event_days].to_numpy()
    return np.searchsorted(event_dates, right, side="right") > np.searchsorted(event_dates, left, side="right")

def price_factors(panel, days, ends, market):
    used = ["date", "code", "close", "adj_factor", "amount", "volume", "low", "high", "tradestatus", "is_st"]
    rules = pd.read_csv(ROOT / "quality_review/exclusion_rules.csv", parse_dates=["affected_return_date"])
    events = pd.read_csv(ROOT / "audit/factor_decrease_events.csv", parse_dates=["date"])
    results = []
    for code, signals in panel.groupby("code"):
        path = ROOT / "merged/individual_stocks" / f"{code}.parquet"
        raw = pd.read_parquet(path, columns=used, filters=[("date", "<=", days.max())])
        assert raw.code.eq(code).all() and raw.date.is_unique, path
        x = raw.set_index("date").reindex(days)
        good_price = x.close.gt(0) & x.adj_factor.gt(0) & np.isfinite(x.close * x.adj_factor)
        trade = x.tradestatus.eq(1) & x.volume.gt(0)
        adjusted = (x.close * x.adj_factor).where(good_price)
        affected = set(rules.loc[rules.code.eq(code), "affected_return_date"]).union(
            events.loc[events.code.eq(code), "date"])
        breaks = pd.Series(days.isin(affected), index=days)
        daily = adjusted.pct_change(fill_method=None).where(trade & ~breaks)
        vwap = x.amount / x.volume
        bad_unit = trade & x.amount.gt(0) & x.low.gt(0) & x.high.gt(0) & ((vwap < x.low * .999) | (vwap > x.high * 1.001))
        liquidity = (daily.abs() / x.amount).where(x.amount.gt(0) & np.isfinite(x.amount) & ~bad_unit)
        valid_liquidity = liquidity.dropna()
        illiq = valid_liquidity.rolling(20, min_periods=20).mean().reindex(days).ffill()
        adj_month = pd.Series(adjusted.where(trade).reindex(ends.to_numpy()).to_numpy(), index=ends.index)
        break_month = pd.Series(breaks.groupby(days.to_period("M")).any()).reindex(ends.index, fill_value=False)
        stock_month = adj_month.pct_change(fill_method=None).where(~break_month)
        mom = (1 + stock_month).shift(2).rolling(11, min_periods=11).apply(np.prod, raw=True) - 1
        residual = residual_out_of_sample(stock_month, market.market_return)
        residual_window = residual.shift(2).rolling(11, min_periods=11)
        residual_mom = residual_window.sum() / residual_window.std(ddof=1).where(residual_window.std(ddof=1).gt(0))
        on_date = pd.DatetimeIndex(signals.signal_date)
        on_month = on_date.to_period("M")
        sel = x.reindex(on_date).copy()
        sel["code"] = code
        sel["adjusted_close"] = adjusted.reindex(on_date)
        sel["low_vol"] = -daily.shift(1).rolling(60, min_periods=54).std(ddof=1).reindex(on_date)
        sel["amihud"] = -np.log(illiq.reindex(on_date).where(lambda q:q.gt(0)))
        sel["mom"] = mom.reindex(on_month).to_numpy()
        sel["residual_mom"] = residual_mom.reindex(on_month).to_numpy()
        sel["signal_trade"] = (trade & good_price).reindex(on_date)
        final_month=on_month+1
        final_dates=ends.reindex(final_month)
        target=adj_month.reindex(final_month).to_numpy()
        affected=crosses(breaks,on_date.to_numpy(),final_dates.to_numpy())
        allowed=((on_month<=DEV_END)&(final_month<=DEV_END))|((on_month>DEV_END)&(final_month<=END))
        sel["forward_1m_date"]=final_dates.where(allowed).to_numpy()
        sel["forward_1m"]=np.where(allowed&sel.signal_trade&np.isfinite(target)&~affected,target/sel.adjusted_close-1,np.nan)
        results.append(sel.reset_index(names="signal_date"))
    return panel.merge(pd.concat(results, ignore_index=True), on=["code", "signal_date"], validate="one_to_one")

def standardize(values,keys):
    groups=values.groupby(keys)
    lo,hi=[groups.transform("quantile",q=q) for q in CFG["winsor_quantiles"]]
    clipped=values.clip(lo,hi)
    group=clipped.groupby(keys)
    return (clipped-group.transform("mean"))/group.transform("std").where(lambda x:x.gt(0))

def process(panel):
    panel["eligible"] = panel.is_st.eq(0) & panel.listed_days.ge(CFG["min_listing_days"]) & panel.signal_trade
    for col in COLS:
        panel[col+"_z"]=standardize(panel[col].where(panel.eligible&np.isfinite(panel[col])),panel.month)
    panel["all_eight_valid"] = panel[[c + "_z" for c in COLS.values()]].notna().all(axis=1)
    panel = panel.sort_values(["signal_date", "code"]).reset_index(drop=True)
    assert len(panel) == 84 * 300
    assert not panel[["code", "signal_date"]].duplicated().any()
    assert panel.loc[panel.forward_1m.notna(),"forward_1m_date"].max().to_period("M")<=END
    return panel

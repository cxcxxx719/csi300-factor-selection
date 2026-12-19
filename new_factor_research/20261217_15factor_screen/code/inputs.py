from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
WORKSPACE = RUN.parents[1]
LEGACY = WORKSPACE / "output/final_report_delivery"
SNAPSHOT = LEGACY / "data/snapshot"
LIBRARY = WORKSPACE / "csi300_data/financial_data/unified_download/results"
BENCHMARK = WORKSPACE / "output/benchmark_total_return/daily_benchmark_aligned.csv"
COURSE = WORKSPACE / "code/data"
QUOTES = SNAPSHOT / "merged/individual_stocks"
STAGING = RUN / "data/staging"
SCREEN = RUN / "results/screening"

sys.path.insert(0, str(LEGACY / "code"))
import eight_factor_sources as old

FACTORS = {
    "BP": "bp", "ROE": "roe", "CFQ": "cash_quality", "EG": "earnings_growth",
    "MOM": "mom", "RMOM": "residual_mom", "LowVol": "low_vol", "Amihud": "amihud",
    "EP": "ep", "CFOM": "cfom", "REV20": "rev20", "IVOL60": "ivol60",
    "SIZE": "size", "ABTURN": "abturn", "DROE_YOY": "droe_yoy",
}
NAMES = list(FACTORS)
KEY = ["code", "signal_date"]
END = pd.Timestamp("2022-12-31")
FIRST_OPEN, LAST_OPEN = map(pd.Timestamp, ("2019-03-01", "2022-12-01"))


def csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def benchmark():
    data = pd.read_csv(BENCHMARK, parse_dates=["date"]).set_index("date", verify_integrity=True).loc[:END]
    implied = data.official_total_close * data.price_open / data.price_close
    np.testing.assert_allclose(data.total_open, data.official_total_open.combine_first(implied))
    return data


def bad_dates():
    paths = [("audit/factor_decrease_events.csv", "date"),
             ("quality_review/exclusion_rules.csv", "affected_return_date")]
    frames = []
    for filename, column in paths:
        data = pd.read_csv(SNAPSHOT / filename, usecols=["code", column], parse_dates=[column])
        frames.append(data.rename(columns={column: "date"}))
    return {k: pd.DatetimeIndex(g.date.unique()).sort_values()
            for k, g in pd.concat(frames).groupby("code")}


def public_candidates(panel, filename, fields):
    cols = ["canonical_code", "statDate", "pubDate", *fields]
    raw = pd.read_csv(LIBRARY / filename, usecols=cols, parse_dates=["statDate", "pubDate"])
    raw = raw.rename(columns={"canonical_code": "code"}).dropna(subset=["statDate", "pubDate"])
    raw = raw.loc[raw.statDate.le(raw.pubDate) & raw.pubDate.lt(panel.signal_date.max())].copy()
    for field in fields:
        raw[field] = pd.to_numeric(raw[field], errors="coerce")
        conflict = raw.groupby(["code", "statDate", "pubDate"])[field].transform("nunique").gt(1)
        raw[f"{field}_conflict"] = conflict
        raw.loc[conflict | ~np.isfinite(raw[field]), field] = np.nan
    raw = raw.groupby(["code", "statDate", "pubDate"], sort=False, as_index=False).first()
    keys = panel[KEY].assign(row=panel.index)
    candidates = keys.merge(raw, on="code", how="inner")
    eligible = candidates.pubDate.lt(candidates.signal_date)
    return candidates.loc[eligible].sort_values(
        ["row", "statDate", "pubDate"], ascending=[True, False, False], kind="stable"
    )


def financial(panel):
    profit = public_candidates(panel, "profit_raw.csv", ["epsTTM", "totalShare", "roeAvg"])
    cash = public_candidates(panel, "cash_flow_raw.csv", ["CFOToOR"])
    for field, candidates in [
        ("epsTTM", profit), ("totalShare", profit), ("roeAvg", profit), ("CFOToOR", cash)
    ]:
        chosen = candidates.drop_duplicates("row").set_index("row")
        panel[[f"{field}_stat", f"{field}_pub"]] = chosen[["statDate", "pubDate"]]
        panel[field] = chosen[field]
        panel[f"{field}_conflict"] = chosen[f"{field}_conflict"].reindex(
            panel.index, fill_value=False
        ).astype(bool)
    known_quarter = panel.roeAvg_stat.dt.to_period("Q")
    quarters = profit.statDate.dt.to_period("Q")
    matching = profit.loc[quarters.eq(profit.row.map(known_quarter) - 4)]
    previous = matching.drop_duplicates("row").set_index("row")
    panel[["roe_prior_stat", "roe_prior_pub"]] = previous[["statDate", "pubDate"]]
    panel["roe_prior"] = previous.roeAvg
    panel["roe_prior_conflict"] = previous.roeAvg_conflict.reindex(panel.index, fill_value=False).astype(bool)
    panel["ep"] = panel.epsTTM / panel.close.where(panel.close.gt(0))
    panel["cfom"] = panel.CFOToOR
    panel["estimated_mv_cny"] = panel.close.where(panel.close.gt(0)) * panel.totalShare.where(panel.totalShare.gt(0))
    panel["size"] = -np.log(panel.estimated_mv_cny)
    panel["droe_yoy"] = panel.roeAvg - panel.roe_prior
    for field in ["epsTTM", "totalShare", "roeAvg", "CFOToOR", "roe_prior"]:
        known = panel[f"{field}_pub"].notna()
        assert panel.loc[known, f"{field}_pub"].lt(panel.loc[known, "signal_date"]).all()
        assert panel.loc[known, f"{field}_stat"].le(panel.loc[known, f"{field}_pub"]).all()
    return panel


def calendar_table(days, ends):
    first = pd.Series(days, index=days.to_period("M")).groupby(level=0).first()
    months = ends.loc["2016-01":"2022-12"].index
    table = pd.DataFrame({
        "signal_date": ends.reindex(months).to_numpy(),
        "execution_date": first.reindex(months + 1).to_numpy(),
        "end_execution": first.reindex(months + 2).to_numpy(),
    })
    table["in_screening_book"] = table.execution_date.ge(FIRST_OPEN) & table.end_execution.le(LAST_OPEN)
    assert table.in_screening_book.sum() == 45
    return table


def price_features(panel, days, ends, calendar, flags):
    stock_fields = ["date", "open", "close", "adj_factor", "volume", "tradestatus", "turnover_rate"]
    index = pd.read_csv(SNAPSHOT / "index/csi300_index.csv", parse_dates=["date"]).set_index("date")
    market = index.close.reindex(days).pct_change(fill_method=None)
    calendar = calendar.set_index("signal_date")
    items, label_items, execution = [], [], []
    for code, rows in panel.groupby("code"):
        f = pd.read_parquet(QUOTES / f"{code}.parquet", columns=stock_fields,
                            filters=[("date", "<=", days.max())]).set_index("date", verify_integrity=True)
        f = f.reindex(days)
        date = pd.DatetimeIndex(rows.signal_date)
        bad = pd.Series(days.isin(flags.get(code, ())), index=days)
        trading = f.tradestatus.eq(1) & f.volume.gt(0)
        close = (f.close * f.adj_factor).where(f.close.gt(0) & f.adj_factor.gt(0))
        ret = close.pct_change(fill_method=None).where(trading & ~bad)
        open_adj = (f.open * f.adj_factor).where(f.tradestatus.eq(1) & f.open.gt(0) & f.adj_factor.gt(0))
        close_traded = close.where(trading)
        close_mark = close.where(f.tradestatus.eq(1))
        reversal = -(close_traded / close_traded.shift(20) - 1)
        observed = close.notna().rolling(21, min_periods=21).sum().eq(21)
        reversal = reversal.where(observed & bad.rolling(20, min_periods=20).sum().eq(0))
        y = ret.where(market.notna())
        x = market.where(y.notna())
        yw = y.rolling(60, min_periods=54)
        xw = x.rolling(60, min_periods=54)
        variance = xw.var()
        residual_var = yw.var() - yw.cov(x).pow(2) / variance.where(variance.gt(0))
        ivol = -np.sqrt(residual_var.clip(lower=0))
        turn = f.turnover_rate.where(trading & np.isfinite(f.turnover_rate) & f.turnover_rate.ge(0))
        short = turn.rolling(20, min_periods=15).mean()
        long = turn.rolling(250, min_periods=188).mean()
        short_count = turn.rolling(20, min_periods=1).count()
        long_count = turn.rolling(250, min_periods=1).count()
        abturn = (-short / long.where(long.gt(0))).where(np.arange(len(days)) >= 249)
        values = pd.DataFrame({
            "rev20": reversal, "ivol60": ivol, "ivol_pair_days": y.rolling(60, min_periods=1).count(),
            "abturn": abturn, "abturn_strict": abturn.where(short_count.eq(20) & long_count.eq(250)),
            "turnover_days_20": short_count, "turnover_days_250": long_count,
            "sigma_60": ret.rolling(60, min_periods=54).std(ddof=1),
            "valid_returns_60": ret.rolling(60, min_periods=1).count(),
        }, index=days).reindex(date)
        items.append(values.assign(code=code).reset_index(names="signal_date"))
        start_open = calendar.execution_date.reindex(date).to_numpy(dtype="datetime64[ns]")
        end_open = calendar.end_execution.reindex(date).to_numpy(dtype="datetime64[ns]")
        events = days[bad].to_numpy()
        labels = pd.DataFrame({"signal_date": date, "code": code, "start_execution": start_open,
                               "end_execution": end_open})
        start_close = close_traded.reindex(date).to_numpy()
        for span in (1, 2, 3):
            target = ends.reindex(date.to_period("M") + span).to_numpy(dtype="datetime64[ns]")
            crossed = np.searchsorted(events, target, side="right") > np.searchsorted(
                events, date.to_numpy(), side="right"
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                label = close_traded.reindex(target).to_numpy() / start_close - 1
            labels[f"close_date_{span}"] = target
            labels[f"close_return_{span}"] = np.where(~crossed & np.isfinite(label), label, np.nan)
        open_crossed = np.searchsorted(events, end_open, side="right") > np.searchsorted(
            events, start_open, side="right"
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            label_open = open_adj.reindex(end_open).to_numpy() / open_adj.reindex(start_open).to_numpy() - 1
        labels["open_return"] = np.where(~open_crossed & np.isfinite(label_open), label_open, np.nan)
        labels["open_label_reason"] = np.select(
            [pd.isna(end_open), open_crossed, ~np.isfinite(label_open)],
            ["outside_screening_calendar", "adjustment_anomaly", "invalid_open_endpoint"], default="ok"
        )
        labels["close_label_reason"] = np.select(
            [labels.close_date_1.isna(), crossed_for_one(events, date, labels.close_date_1),
             labels.close_return_1.isna()],
            ["outside_screening_calendar", "adjustment_anomaly", "invalid_close_endpoint"], default="ok"
        )
        label_items.append(labels)
        marks = pd.DataFrame({"open_raw": f.open, "open_adj": open_adj, "close_adj": close_mark})
        execution.append(marks.loc[FIRST_OPEN:LAST_OPEN].assign(code=code).reset_index(names="date"))
    return tuple(pd.concat(part, ignore_index=True) for part in (items, label_items, execution))


def crossed_for_one(events, dates, targets):
    return np.searchsorted(events, targets.to_numpy(), side="right") > np.searchsorted(
        events, dates.to_numpy(), side="right"
    )


def crosscheck(panel):
    sample = panel.loc[panel.eligible & panel.code.str.endswith(".SH")].copy()
    sample["split"] = np.where(sample.signal_date.dt.year.le(2020), "development", "validation")
    jobs = [("EP", "pe_ttm_sh.csv", "ep", "pe_ttm"), ("SIZE", "total_mv_sh.csv", "estimated_mv_cny", "mv_cny")]
    summaries = []
    for factor, filename, field, ref in jobs:
        file = COURSE / filename
        known = set(pd.read_csv(file, nrows=0).columns)
        columns = ["date", *sorted(known.intersection(sample.code.unique()))]
        wide = pd.read_csv(file, usecols=columns, parse_dates=["date"]).set_index("date")
        points = wide.reindex(sample.signal_date.unique()).stack().rename(ref)
        points.index.names = ["signal_date", "code"]
        data = sample.merge(points.reset_index(), on=KEY, how="left", validate="one_to_one")
        if factor == "EP":
            data[ref] = (1 / data[ref].where(data[ref].ne(0))).replace([np.inf, -np.inf], np.nan)
        else:
            data[ref] = data[ref].where(data[ref].gt(0)) * 10_000
        data["absolute_error"] = (data[field] - data[ref]).abs()
        data["relative_error"] = data["absolute_error"] / data[ref].abs().where(data[ref].ne(0))
        data["signed_error"] = data[field] - data[ref]
        matched = data.dropna(subset=[field, ref])
        csv(data[KEY + ["split", field, ref, "signed_error", "absolute_error", "relative_error"]],
            SCREEN / f"{factor}_sh_crosscheck_detail.csv")
        for (split, day), group in data.groupby(["split", "signal_date"]):
            pair = matched.loc[matched.signal_date.eq(day)]
            a = pair.sort_values([field, "code"]).head(30)
            b = pair.sort_values([ref, "code"]).head(30)
            rho = pair[field].corr(pair[ref], method="spearman") if len(pair) >= 5 else np.nan
            summaries.append(dict(
                factor=factor, split=split, signal_date=day, eligible_sh=len(group), paired=len(pair),
                rank_corr=rho, median_abs_error=pair.absolute_error.median(),
                median_relative_error=pair.relative_error.median(),
                p90_relative_error=pair.relative_error.quantile(.9),
                small_top30_overlap=len(set(a.code) & set(b.code)) / 30 if factor == "SIZE" and len(pair) >= 30 else np.nan,
                positive_reference_share=pair[ref].gt(0).mean(),
            ))
    csv(pd.DataFrame(summaries), SCREEN / "sh_crosschecks_monthly.csv")


def build():
    panel, days, ends, market = old.load_base()
    panel = old.process(old.price_factors(old.financial_factors(panel), days, ends, market))
    cal = calendar_table(days, ends)
    price, labels, marks = price_features(panel, days, ends, cal, bad_dates())
    panel = financial(panel.merge(price, on=KEY, validate="one_to_one"))
    for factor, field in FACTORS.items():
        values = panel[field].where(panel.eligible & np.isfinite(panel[field]))
        if factor in list(FACTORS)[:8]:
            pd.testing.assert_series_equal(panel[f"{field}_z"], old.standardize(values, panel.month), check_names=False)
            panel[factor] = panel[f"{field}_z"]
        else:
            panel[factor] = old.standardize(values, panel.month)
    panel["ABTURN_strict"] = old.standardize(panel.abturn_strict.where(panel.eligible), panel.month)
    check = panel[KEY + ["forward_1m"]].merge(labels, on=KEY, validate="one_to_one")
    same_split = check.close_date_1.le(
        check.signal_date.dt.year.le(2020).map({True: pd.Timestamp("2020-12-31"), False: END})
    )
    np.testing.assert_allclose(check.forward_1m, check.close_return_1.where(same_split))
    assert not panel[KEY].duplicated().any() and panel.groupby("signal_date").size().eq(300).all()
    assert panel.signal_date.max() <= END and all(panel[name].notna().any() for name in NAMES)
    crosscheck(panel)
    panel.drop(columns=["forward_1m", "forward_1m_date"]).to_parquet(STAGING / "signal_panel.parquet", index=False)
    labels.to_parquet(STAGING / "return_labels.parquet", index=False)
    marks.to_parquet(STAGING / "execution_marks.parquet", index=False)
    csv(cal, STAGING / "rebalance_calendar.csv")
    print(f"Signal rows={len(panel)} months={panel.signal_date.nunique()}", flush=True)


if __name__ == "__main__":
    build()

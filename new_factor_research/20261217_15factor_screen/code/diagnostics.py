import numpy as np
import pandas as pd
from scipy.stats import norm, t
from statsmodels.stats.multitest import multipletests

from inputs import BENCHMARK, KEY, NAMES, RUN, SCREEN, STAGING, benchmark, csv
from portfolio_engine import drawdown


def candidates():
    source = pd.read_csv(RUN / "config/candidates.csv").set_index("model", verify_integrity=True)
    factors = {key: tuple(value.split("+")) for key, value in source.factors.items()}
    assert set().union(*map(set, factors.values())) == set(NAMES)
    assert all(set(factors[k]) > set(factors[b]) for k, b in source.base.dropna().items())
    return source, factors


def all_months(signals):
    return signals.groupby("signal_date", sort=True)


def scores(frame, name, factors):
    return frame.loc[:, list(factors)].mean(axis=1, skipna=False).rename(name)


def add_scores(signal, models):
    return signal.assign(**{model: scores(signal, model, fs) for model, fs in models.items()})


def monthly(signal, name, label="close_return_1"):
    rows = []
    for day, frame in all_months(signal):
        q = frame[["code", name, label]].dropna()
        n = len(q)
        row = {"signal_date": day, "n": n}
        if n >= 5 and q[label].nunique() >= 2 and q[name].nunique() >= 2:
            x = q[name]
            y = q[label]
            rank = q.sort_values([name, "code"])[label].to_numpy()
            means = np.array([a.mean() for a in np.array_split(rank, 5)])
            row.update(
                ic=x.corr(y), rank_ic=x.rank().corr(y.rank()), spread=means[4]-means[0],
                monotonic=float(pd.Series(range(1, 6)).corr(pd.Series(means), method="spearman")),
                **{f"q{i}": v for i, v in enumerate(means, start=1)},
            )
        rows.append(row)
    columns = ["signal_date", "n", "ic", "rank_ic", "spread", "monotonic", "q1", "q2", "q3", "q4", "q5"]
    return pd.DataFrame(rows, columns=columns).set_index("signal_date")


def mean_test(series):
    series = series.dropna().sort_index()
    n = len(series)
    if not n:
        return dict(mean=np.nan, sd=np.nan, ratio=np.nan, positive=np.nan,
                    ordinary_t=np.nan, ordinary_p=np.nan, hac_t=np.nan, hac_p=np.nan)
    value = series.mean()
    sd = series.std(ddof=1) if n > 1 else np.nan
    ratio = value / sd if sd > 0 else np.nan
    ordinary = np.sqrt(n) * ratio
    monthly_index = series.index.to_period("M")
    errors = (series - value).set_axis(monthly_index)
    product = np.dot(errors, errors)
    for lag in (1, 2, 3):
        delayed = errors.set_axis(monthly_index + lag).reindex(monthly_index, fill_value=0)
        product += 2 * (1 - lag / 4) * np.dot(errors, delayed)
    se = np.sqrt(max(0., product)) / n
    hac = value / se if se > 0 and n > 1 else np.nan
    return dict(mean=value, sd=sd, ratio=ratio, positive=series.gt(0).mean(),
                ordinary_t=ordinary, ordinary_p=2 * t.sf(abs(ordinary), n-1),
                hac_t=hac, hac_p=2 * norm.sf(abs(hac)))


def summarize(frame, benchmark_return=None):
    valid = frame.rank_ic.notna()
    row = dict(stock_months=int(frame.loc[valid, "n"].sum()), months=int(valid.sum()))
    row.update({f"{c}_{k}": v for c in ("ic", "rank_ic", "spread")
                for k, v in mean_test(frame[c]).items()})
    for col in ("q1", "q2", "q3", "q4", "q5", "monotonic"):
        row[f"{col}_mean"] = frame[col].mean()
    q5 = frame.q5.dropna()
    q5_test = mean_test(q5)
    row["q5_sharpe"] = np.sqrt(12) * q5_test["ratio"]
    contiguous = bool(len(q5)) and q5.index.to_period("M").asi8[-1] - q5.index.to_period("M").asi8[0] + 1 == len(q5)
    row["q5_return_path_contiguous"] = contiguous
    row["q5_linked_cumulative"] = np.prod(1 + q5) - 1 if len(q5) else np.nan
    row["q5_max_drawdown_contiguous"] = drawdown((1 + q5).cumprod()) if contiguous else np.nan
    if benchmark_return is not None:
        row["q5_excess_mean"] = (q5 - benchmark_return.reindex(q5.index)).mean()
    return row


def keep_segment_labels(labeled):
    labeled = labeled.copy()
    end = labeled.split.map({"development": pd.Timestamp("2020-12-31"),
                             "validation": pd.Timestamp("2022-12-31")})
    for n in (1, 2, 3):
        labeled[f"close_return_{n}"] = labeled[f"close_return_{n}"].where(labeled[f"close_date_{n}"].le(end))
    return labeled


def signal_coverage(frame, factor):
    used = frame[factor].notna()
    eligible = frame.eligible
    coverage = dict(
        universe_rows=len(frame), eligible_rows=int(eligible.sum()), usable_rows=int(used.sum()),
        usable_fraction_universe=used.mean(), usable_fraction_eligible=used.sum()/eligible.sum(),
        usable_months=frame.loc[used].signal_date.nunique(), usable_stocks=frame.loc[used].code.nunique(),
        first_signal=frame.loc[used].signal_date.min(), last_signal=frame.loc[used].signal_date.max(),
    )
    return coverage


def bh_by(table):
    for _, g in table.groupby(["split", "sample"]):
        for test in ("ic", "rank_ic", "spread"):
            p = g[f"{test}_hac_p"].dropna()
            table.loc[g.index, f"{test}_test_count"] = len(p)
            if not p.empty:
                for suffix in ("bh", "by"):
                    table.loc[p.index, f"{test}_{suffix}_q"] = multipletests(p, method=f"fdr_{suffix}")[1]
    return table


def flag_missing(frame, factor):
    price_sources = {
        "REV20": "price_endpoints_or_adjustment_anomaly", "IVOL60": "insufficient_paired_days_or_market_variance",
        "ABTURN": "insufficient_turnover_observations_or_nonpositive_long_mean",
        "RMOM": "residual_warmup_or_price_history", "MOM": "insufficient_monthly_price_history",
        "LowVol": "insufficient_valid_returns", "Amihud": "insufficient_valid_liquidity_observations",
    }
    if factor == "BP":
        reason = np.where(frame.pbMRQ.isna(), "missing_exact_pb", "nonpositive_pb")
    elif factor == "EP":
        reason = np.select([frame.epsTTM_conflict, frame.epsTTM_pub.isna()],
                           ["same_disclosure_conflict", "no_known_report"], default="missing_epsTTM")
    elif factor == "CFOM":
        reason = np.select([frame.CFOToOR_conflict, frame.CFOToOR_pub.isna()],
                           ["same_disclosure_conflict", "no_known_report"], default="missing_CFOToOR")
    elif factor == "SIZE":
        reason = np.select([frame.totalShare_conflict, frame.totalShare_pub.isna()],
                           ["same_disclosure_conflict", "no_known_report"], default="missing_or_nonpositive_totalShare")
    elif factor == "DROE_YOY":
        reason = np.select(
            [frame.roeAvg_conflict | frame.roe_prior_conflict, frame.roeAvg_pub.isna(),
             frame.roeAvg.isna(), frame.roe_prior_pub.isna()],
            ["same_disclosure_conflict", "no_known_current_report", "missing_current_ROE",
             "no_known_same_quarter_prior_year"], default="missing_prior_ROE",
        )
    else:
        reason = price_sources.get(factor, "missing_pit_value_or_legacy_financial_rule")
    from inputs import FACTORS
    return np.select(
        [frame[factor].notna(), frame.listed_days.isna() | frame.listed_days.lt(120),
         ~frame.is_st.eq(0), ~frame.signal_trade, frame[FACTORS[factor]].notna()],
        ["ok", "listing_age", "ST_or_ST_status_missing", "invalid_signal_trade",
         "zero_or_unavailable_cross_section_std"], default=reason,
    )


def single_factor(panel, label_close):
    results, history, missing, coverage, abterm = [], [], [], [], []
    memberships = []
    for split, group in panel.groupby("split", sort=False):
        for factor in NAMES:
            reasons = group[KEY].assign(factor=factor, reason=flag_missing(group, factor))
            missing.append(reasons)
            coverage.append({
                **signal_coverage(group, factor), "split": split, "factor": factor,
                "main_missing_reason_eligible": reasons.loc[group.eligible & group[factor].isna(), "reason"].mode().str.cat(sep=" | "),
            })
        finite_all = group.dropna(subset=NAMES)
        memberships.append(finite_all[KEY + ["split", "close_date_1", "close_return_1"]].assign(sample="all_15"))
        for sample, subset in (("native", group), ("all_15", finite_all)):
            for factor in NAMES:
                diag = monthly(subset, factor)
                signal_stats = signal_coverage(group, factor)
                results.append(dict(split=split, sample=sample, factor=factor, version="v1",
                                    **signal_stats, **summarize(diag, label_close)))
                history.append(diag.reset_index().assign(split=split, factor=factor, sample=sample))
        strict = group.dropna(subset=["ABTURN", "ABTURN_strict"])
        for name, subset in (("main_75_native", group), ("main_75_on_strict", strict),
                             ("strict_100", strict.rename(columns={"ABTURN": "ABTURN_main", "ABTURN_strict": "ABTURN"}))):
            abterm.append(dict(split=split, variant=name, **summarize(monthly(subset, "ABTURN"), label_close)))
    csv(bh_by(pd.DataFrame(results)), SCREEN / "factor_coverage_and_single_factor.csv")
    csv(pd.DataFrame(coverage), SCREEN / "factor_coverage_by_split.csv")
    csv(pd.DataFrame(abterm), SCREEN / "ABTURN_strict_diagnostics.csv")
    coverage_month = panel.groupby(["split", "signal_date"])[NAMES].count().reset_index()
    csv(coverage_month, SCREEN / "factor_coverage_monthly.csv")
    pd.concat(missing).to_parquet(SCREEN / "factor_missing_by_stock_month.parquet", index=False)
    pd.concat(memberships).to_parquet(SCREEN / "single_factor_common_stock_months.parquet", index=False)
    output = pd.concat(history, ignore_index=True).sort_values(["split", "factor", "sample", "signal_date"])
    for i in range(1, 6):
        output[f"q{i}_linked_nav"] = output.groupby(["split", "factor", "sample"])[f"q{i}"].transform(
            lambda values: (1 + values).cumprod()
        )
    csv(output, SCREEN / "single_factor_monthly.csv")
    return output


def correlations(panel):
    matrices, overlaps = [], []
    for day, g in all_months(panel):
        for method in ("pearson", "spearman"):
            corr = g[NAMES].corr(method=method, min_periods=5)
            n = g[NAMES].notna().astype(int)
            pairs = n.T @ n
            index = pd.MultiIndex.from_product([NAMES, NAMES], names=["factor_a", "factor_b"])
            table = pd.DataFrame({"corr": corr.to_numpy().ravel(), "n": pairs.to_numpy().ravel()}, index=index)
            matrices.append(table.reset_index().assign(signal_date=day, split=g.split.iat[0], method=method))
        for i, a in enumerate(NAMES):
            for b in NAMES[i+1:]:
                available = g.dropna(subset=[a, b])
                if len(available) >= 30:
                    pick_a = available.sort_values([a, "code"], ascending=[False, True]).head(30)
                    pick_b = available.sort_values([b, "code"], ascending=[False, True]).head(30)
                    overlaps.append(dict(signal_date=day, a=a, b=b, n=len(available),
                                         overlap=len(set(pick_a.code) & set(pick_b.code))/30))
    data = pd.concat(matrices, ignore_index=True)
    csv(data, SCREEN / "factor_correlations_monthly.csv")
    csv(pd.DataFrame(overlaps), SCREEN / "factor_top30_overlap_monthly.csv")
    return data


def pair_stats(a, b):
    diff = a[["rank_ic", "spread", "q5"]] - b[["rank_ic", "spread", "q5"]]
    return {f"delta_{c}_{k}": value for c in diff for k, value in mean_test(diff[c]).items()}


def run():
    signal = pd.read_parquet(STAGING / "signal_panel.parquet")
    labels = pd.read_parquet(STAGING / "return_labels.parquet")
    raw = signal.merge(labels, on=KEY, validate="one_to_one")
    panel = keep_segment_labels(raw)
    ix = benchmark().official_total_close
    month_end = ix.groupby(ix.index.to_period("M")).tail(1)
    ix_returns = (month_end.shift(-1) / month_end - 1)
    output = single_factor(panel, ix_returns)
    corr = correlations(panel)
    return output, corr


if __name__ == "__main__":
    run()

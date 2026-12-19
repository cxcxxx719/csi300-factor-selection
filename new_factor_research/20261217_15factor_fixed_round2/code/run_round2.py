from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

RUN = Path(__file__).resolve().parents[1]
ROUND1 = RUN.with_name("20261217_15factor_screen")
RESULTS = RUN / "results"
LEDGERS = RESULTS / "ledgers"
sys.path.insert(0, str(ROUND1 / "code"))

from books import market, reconcile, target_schedule
from diagnostics import add_scores, keep_segment_labels, mean_test, monthly, pair_stats, signal_coverage
from inputs import BENCHMARK, END, FIRST_OPEN, KEY, LAST_OPEN, LEGACY, NAMES, SNAPSHOT, STAGING, benchmark, csv
from portfolio_engine import INITIAL, SIZE, drawdown, fees, monthly_metrics, simulate

STAGES = {0: "2019–2020", 1: "2021–2022"}


@dataclass
class Book:
    monthly: pd.DataFrame
    daily: pd.DataFrame
    targets: pd.DataFrame
    available: pd.Series
    weights: str = "W0"


def source_manifest():
    files = [
        *(STAGING / f for f in ["signal_panel.parquet", "return_labels.parquet",
                                "execution_marks.parquet", "rebalance_calendar.csv"]),
        *(ROUND1 / "code" / f for f in ["inputs.py", "diagnostics.py", "books.py"]),
        ROUND1 / "results/screening/screening_portfolio_comparison.csv",
        SNAPSHOT / "trading_status/security_master.csv", BENCHMARK,
        LEGACY / "code/portfolio_engine.py",
    ]
    files.extend(sorted((RUN / "config").glob("*")))
    files.extend(sorted((RUN / "code").glob("*.py")))
    rows = []
    for path in files:
        root = RUN.parents[1]
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        rows.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=digest))
    return pd.DataFrame(rows)


def load():
    # Projected reads guarantee that future labels cannot reach order generation.
    cols = [*KEY, "split", "eligible", "sigma_60", "valid_returns_60", *NAMES]
    signals = pd.read_parquet(STAGING / "signal_panel.parquet", columns=cols)
    labels = pd.read_parquet(STAGING / "return_labels.parquet", columns=[
        *KEY, *[f"close_{kind}_{n}" for kind in ("date", "return") for n in (1, 2, 3)]
    ])
    cal = pd.read_csv(STAGING / "rebalance_calendar.csv",
                      parse_dates=["signal_date", "execution_date", "end_execution"])
    cal = cal.loc[cal.in_screening_book].copy()
    marks = pd.read_parquet(STAGING / "execution_marks.parquet")
    index = benchmark().loc[FIRST_OPEN:LAST_OPEN]
    assert len(signals) == 84 * 300 and not signals.duplicated(KEY).any()
    assert signals.signal_date.max() <= END and not signals.loc[~signals.eligible, NAMES].notna().any().any()
    assert labels.filter(regex="^close_date_").max().max() <= END
    assert marks.date.max() == LAST_OPEN and cal.execution_date.is_monotonic_increasing
    assert len(cal) == 45 and cal.execution_date.iloc[0] == FIRST_OPEN and cal.end_execution.iloc[-1] == LAST_OPEN
    assert cal.end_execution.iloc[:-1].tolist() == cal.execution_date.iloc[1:].tolist()
    assert fees("buy") == .0013 and fees("sell") == .0023
    return signals, labels, cal, marks, index


def apply_fdr(frame, groups, fields):
    for _, sample in frame.groupby(groups, sort=False):
        for name in fields:
            p = sample[f"{name}_hac_p"].dropna()
            if not p.empty:
                frame.loc[p.index, f"{name}_bh_q"] = multipletests(p, method="fdr_bh")[1]
    return frame


def predictive_fields(frame):
    valid = frame.rank_ic.notna()
    rank = mean_test(frame.rank_ic)
    return dict(
        prediction_months=int(valid.sum()), prediction_stock_months=int(frame.loc[valid, "n"].sum()),
        rank_ic=rank["mean"], rank_icir=rank["ratio"], positive_rank_ic_months=rank["positive"],
        q5_minus_q1=frame.spread.mean(), q5_mean=frame.q5.mean(),
    )


def prediction_diagnostics(signals, label, models, new):
    panel = keep_segment_labels(signals.merge(label, on=KEY, validate="one_to_one"))
    forecast = panel.loc[panel.close_return_1.notna()]
    records, history, increments, pair_history, pair_keys = [], [], [], [], []
    for split, all_signals in panel.groupby("split", sort=False):
        stage = forecast.loc[forecast.split.eq(split)]
        stage_common = stage.dropna(subset=NAMES)
        for model, fs in models.items():
            own = signal_coverage(all_signals, model)
            for scope, data in [("native", stage), ("all_15", stage_common)]:
                diag = monthly(data, model)
                records.append(dict(model=model, factors="+".join(fs), scope=scope, stage=split,
                                    signal_stock_months=own["usable_rows"], signal_months=own["usable_months"],
                                    signal_universe_share=own["usable_fraction_universe"],
                                    signal_eligible_share=own["usable_fraction_eligible"], **predictive_fields(diag)))
                history.append(diag.reset_index().assign(model=model, scope=scope, stage=split))
        for model, spec in new.iterrows():
            base = spec.paired_base
            for scope, pair in [("pair", stage.dropna(subset=[model, base])), ("all_15", stage_common)]:
                plus = monthly(pair, model)
                ref = monthly(pair, base)
                valid = plus.rank_ic.notna() & ref.rank_ic.notna()
                plus, ref = plus.loc[valid], ref.loc[valid]
                assert plus.n.equals(ref.n)
                keep = pair.loc[pair.signal_date.isin(plus.index), KEY]
                data = plus[["rank_ic", "spread", "n"]].join(ref[["rank_ic", "spread"]], rsuffix="_base")
                data["delta_rank_ic"] = data.rank_ic - data.rank_ic_base
                data["delta_spread"] = data.spread - data.spread_base
                pair_history.append(data.reset_index().assign(model=model, scope=scope, stage=split))
                pair_keys.append(keep.assign(model=model, scope=scope, stage=split))
                increments.append(dict(
                    model=model, base=base, added_factor=spec.added_factor, scope=scope, stage=split,
                    **predictive_fields(plus), **{f"base_{k}": v for k, v in predictive_fields(ref).items()},
                    **pair_stats(plus, ref),
                ))
    csv(pd.DataFrame(records), RESULTS / "prediction_by_stage.csv")
    csv(pd.concat(history, ignore_index=True), RESULTS / "prediction_monthly.csv")
    csv(pd.concat(pair_history, ignore_index=True), RESULTS / "marginal_prediction_monthly.csv")
    pd.concat(pair_keys, ignore_index=True).to_parquet(RESULTS / "paired_prediction_keys.parquet", index=False)
    result = apply_fdr(pd.DataFrame(increments), ["stage", "scope"],
                       ["delta_rank_ic", "delta_spread", "delta_q5"])
    csv(result, RESULTS / "marginal_prediction.csv")
    return result


def book_replay(scope, model, data, cal, mkt):
    chosen = data.loc[data[model].notna()]
    available = chosen.groupby("signal_date").size().reindex(cal.signal_date, fill_value=0)
    assert available.ge(SIZE).all(), (scope, model, available.min())
    schedule, targets = target_schedule(chosen, model, cal)
    month, daily, trades, holdings, contributions = map(pd.DataFrame, simulate(schedule, mkt, LAST_OPEN))
    assert month.start_execution.tolist() == cal.execution_date.tolist()
    assert month.end_execution.tolist() == cal.end_execution.tolist()
    reconcile(month, holdings, contributions)
    for tag, frame in zip(("monthly", "daily", "trades", "holdings", "pnl", "targets"),
                          [month, daily, trades, holdings, contributions, targets]):
        frame.to_parquet(LEDGERS / f"{scope}__{model}__{tag}.parquet", index=False)
    return Book(month, daily, targets, available)


def benchmark_book(index, cal):
    a = index.total_open.reindex(cal.execution_date).to_numpy()
    b = index.total_open.reindex(cal.end_execution).to_numpy()
    month = cal.rename(columns={"execution_date": "start_execution"}).copy()
    month["nav_pre"], month["nav_end"] = a, b
    month["portfolio_return"] = month["benchmark_return"] = b / a - 1
    daily = index.official_total_close.rename("nav").reset_index()
    daily.loc[daily.date.eq(LAST_OPEN), "nav"] = b[-1]
    return Book(month, daily, pd.DataFrame(), pd.Series(dtype=int), weights="index")


def metrics(book, month, annualize=True):
    m = month
    first, last = m.start_execution.iloc[0], m.end_execution.iloc[-1]
    nav_scale = INITIAL if book.weights != "index" else 1.
    inside = book.daily.date.ge(first) & book.daily.date.lt(last)
    path = np.r_[book.daily.loc[inside, "nav"], m.nav_end.iloc[-1] / nav_scale]
    path = path / (m.nav_pre.iloc[0] / nav_scale)
    r, b = m.portfolio_return, m.benchmark_return
    record = dict(
        start_open=first, end_open=last, **monthly_metrics(r, b), max_drawdown=drawdown(path),
        index_cumulative_return=np.prod(1 + b) - 1, cumulative_excess=np.prod(1 + r) - np.prod(1 + b),
    )
    if book.weights != "index":
        record.update(
            average_holdings=m.holdings_count.mean(), average_cash_ratio=m.cash_ratio.mean(),
            annual_one_way_turnover=12*m.turnover_one_way.mean(), fees_cny=m.total_cost.sum(),
            fees_bps_mean=10_000*(m.total_cost/m.nav_pre).mean(),
        )
    if len(book.available):
        eligible = book.available.reindex(m.signal_date)
        record.update(signal_stock_months=int(eligible.sum()), mean_signals=eligible.mean(),
                      min_signals=int(eligible.min()), signal_coverage_of_300=eligible.mean()/300,
                      months_with_top30=int(eligible.ge(SIZE).sum()))
    if not annualize:
        for field in ("annual_return", "index_annual_return", "annual_excess_return"):
            record[field] = np.nan
    if book.weights == "index":
        for field in ("annual_excess_return", "cumulative_excess", "tracking_error", "information_ratio"):
            record[field] = np.nan
    return record


def write_perf(books, config):
    stages, annual, portfolio = [], [], []
    for (scope, model), book in books.items():
        factors = config.at[model, "factors"] if model in config.index else ""
        context = dict(model=model, factors=factors, scope=scope, position_weights=book.weights)
        portfolio.append(dict(**context, **metrics(book, book.monthly)))
        for phase, frame in book.monthly.groupby(book.monthly.start_execution.dt.year.gt(2020).astype(int)):
            stages.append(dict(**context, stage=STAGES[phase], **metrics(book, frame)))
        for year, frame in book.monthly.groupby(book.monthly.start_execution.dt.year):
            annual.append(dict(**context, year=year, complete_12_periods=len(frame) == 12,
                               **metrics(book, frame, annualize=len(frame) == 12)))
    perf = pd.DataFrame(portfolio)
    csv(perf, RESULTS / "portfolio_comparison.csv")
    csv(pd.DataFrame(stages), RESULTS / "portfolio_by_stage.csv")
    csv(pd.DataFrame(annual), RESULTS / "portfolio_by_year.csv")
    return perf


def marginal_books(new, books, paired):
    metrics_to_compare = ["cumulative_return", "annual_return", "annual_excess_return", "sharpe",
                          "information_ratio", "tracking_error", "max_drawdown",
                          "annual_one_way_turnover", "fees_cny"]
    rows, history, target_overlap = [], [], []
    for model, spec in new.iterrows():
        base = spec.paired_base
        for scope in ("pair", "all_15", "native"):
            a, b = paired[model] if scope == "pair" else (books[scope, model], books[scope, base])
            assert a.monthly.start_execution.equals(b.monthly.start_execution)
            assert a.monthly.benchmark_return.equals(b.monthly.benchmark_return)
            if scope in ("pair", "all_15"):
                assert a.available.equals(b.available)
            both = a.monthly[["signal_date", "start_execution", "end_execution", "portfolio_return"]].copy()
            both["baseline_return"] = b.monthly.portfolio_return
            both["delta_net_return"] = both.portfolio_return - both.baseline_return
            history.append(both.assign(model=model, base=base, scope=scope))
            for signal_date, t in a.targets.groupby("signal_date"):
                ref = b.targets.loc[b.targets.signal_date.eq(signal_date), "code"]
                target_overlap.append(dict(scope=scope, model=model, base=base, signal_date=signal_date,
                                           target_overlap=len(set(ref) & set(t.code))/SIZE))
            phase = a.monthly.start_execution.dt.year.gt(2020)
            slices = [("full", a.monthly.index), (STAGES[0], a.monthly.index[~phase]),
                      (STAGES[1], a.monthly.index[phase])]
            for stage, idx in slices:
                ma, mb = a.monthly.loc[idx], b.monthly.loc[idx]
                m, ref = metrics(a, ma), metrics(b, mb)
                d = both.loc[idx].set_index("start_execution").delta_net_return
                paired_return = mean_test(d)
                rows.append(dict(model=model, base=base, added_factor=spec.added_factor,
                                 scope=scope, stage=stage, periods=len(idx),
                                 **{f"{k}_{leg}": stats[k] for leg, stats in [("new", m), ("base", ref)]
                                    for k in metrics_to_compare},
                                 **{f"delta_{k}": m[k] - ref[k] for k in metrics_to_compare},
                                 **{f"delta_monthly_net_{k}": v for k, v in paired_return.items()}))
    total = apply_fdr(pd.DataFrame(rows), ["stage", "scope"], ["delta_monthly_net"])
    csv(total, RESULTS / "marginal_portfolio.csv")
    csv(pd.concat(history, ignore_index=True), RESULTS / "marginal_portfolio_monthly.csv")
    csv(pd.DataFrame(target_overlap), RESULTS / "marginal_target_overlap.csv")
    return total


def verify_prior_controls(perf):
    path = ROUND1 / "results/screening/screening_portfolio_comparison.csv"
    before = pd.read_csv(path).rename(columns={"sample": "scope"})
    before.loc[before.model.eq("H00300"), "position_weights"] = "index"
    x = perf.merge(before, on=["model", "scope", "position_weights"], suffixes=("_now", "_before"))
    assert len(x) == 13
    fields = ["annual_return", "sharpe", "max_drawdown", "information_ratio", "fees_cny"]
    for f in fields:
        np.testing.assert_allclose(x[f"{f}_now"], x[f"{f}_before"], rtol=0, atol=1e-9)
    return len(x)


def run():
    manifest = source_manifest()
    signal, label, cal, marks, index = load()
    config = pd.read_csv(RUN / "config/models.csv").set_index("model", verify_integrity=True)
    new = config.loc[config.role.eq("new")]
    models = {model: tuple(fs.split("+")) for model, fs in config.factors.items()}
    assert len(new) == 6 and len(models) == 12
    for model, spec in new.iterrows():
        assert set(models[model]) - set(models[spec.paired_base]) == {spec.added_factor}
        assert len(models[model]) == len(models[spec.paired_base]) + 1
    ranked = add_scores(signal, models)
    prediction_diagnostics(ranked, label, models, new)

    orders = ranked.loc[ranked.signal_date.isin(cal.signal_date)]
    common = orders.dropna(subset=NAMES)
    mkt = market(marks, index, signal)
    books = {}
    for scope, data in [("all_15", common), ("native", orders)]:
        for model in models:
            books[scope, model] = book_replay(scope, model, data, cal, mkt)
    books["benchmark", "H00300"] = benchmark_book(index, cal)
    paired, key_records = {}, []
    for model, spec in new.iterrows():
        pool = orders.dropna(subset=[model, spec.paired_base])
        key_records.append(pool[KEY].assign(model=model, base=spec.paired_base))
        scope = f"pair_{model}"
        paired[model] = (book_replay(scope, model, pool, cal, mkt),
                         book_replay(scope, spec.paired_base, pool, cal, mkt))
    pd.concat(key_records, ignore_index=True).to_parquet(RESULTS / "paired_portfolio_signal_keys.parquet", index=False)
    perf = write_perf(books, config)
    marginal_books(new, books, paired)
    endpoints = pd.Index([*cal.execution_date, cal.end_execution.iloc[-1]], name="date")
    csv(index.reindex(endpoints)[["total_open", "open_source"]].reset_index(), RESULTS / "benchmark_open_endpoints.csv")
    controls = verify_prior_controls(perf)
    pd.testing.assert_frame_equal(manifest, source_manifest())
    csv(manifest, RUN / "manifest.csv")
    pd.DataFrame([{
        "signal_rows": len(signal), "comparison_rows": len(perf), "w0_replays": len(models)*2+len(paired)*2,
        "prior_comparable_rows_verified": controls, "common_book_stock_months": len(common),
        "opening_periods": len(cal), "latest_signal": signal.signal_date.max(),
        "latest_quote": marks.date.max(), "latest_prediction_label": label.filter(regex="^close_date_").max().max(),
    }]).to_csv(RESULTS / "verification.csv", index=False)
    print(f"{len(books)} comparison paths and {len(paired)} pair replays; {controls} round-one rows reconcile.")


if __name__ == "__main__":
    run()

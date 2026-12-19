import numpy as np
import pandas as pd

from diagnostics import add_scores, candidates
from inputs import (FIRST_OPEN, LAST_OPEN, NAMES, RUN, SCREEN,
                    SNAPSHOT, STAGING, benchmark, csv, old)
import portfolio_engine as engine

def market(marks, ix, signals):
    columns = ["open_raw", "open_adj", "close_adj"]
    dates = ix.index
    codes = tuple(sorted(signals.code.unique()))
    wide = marks.pivot(index="date", columns="code", values=columns)
    fields = [wide[field].reindex(index=dates, columns=codes).to_numpy() for field in columns]
    master = pd.read_csv(SNAPSHOT / "trading_status/security_master.csv", parse_dates=["outDate"])
    listed = master.set_index(old.canonical_codes(master.code), verify_integrity=True).reindex(codes)
    delisted = {j: value for j, value in enumerate(listed.outDate) if pd.notna(value) and value <= dates.max()}
    return engine.Market(dates, codes, *fields, delisted, ix.total_open.to_numpy())


def target_schedule(sample, name, calendar, weighted=False):
    ordered = sample.dropna(subset=name).sort_values(
        ["signal_date", name, "code"], ascending=[True, False, True]
    ).groupby("signal_date", sort=True).head(engine.SIZE)
    grouped = dict(tuple(ordered.groupby("signal_date")))
    schedule, rows = {}, []
    for time in calendar.itertuples(index=False):
        g = grouped.get(time.signal_date, ordered.iloc[:0])
        n = len(g)
        qualified = g.sigma_60.gt(0) & g.valid_returns_60.ge(54) & np.isfinite(g.sigma_60)
        fallback = weighted and not qualified.all()
        weights = 1. / g.sigma_60.to_numpy() if weighted and not fallback else np.ones(n)
        if n:
            weights = weights / (weights.sum() if weighted else engine.SIZE)
        if weighted:
            target = {code: engine.RankedWeight(score, w) for code, score, w in zip(g.code, g[name], weights)}
        else:
            target = dict(zip(g.code, g[name]))
        schedule[time.execution_date] = (time.signal_date, target)
        rows.extend(dict(signal_date=time.signal_date, execution_date=time.execution_date,
                         code=code, rank=j, score=score, weight=w, w1_fallback=fallback)
                    for j, (code, score, w) in enumerate(zip(g.code, g[name], weights), start=1))
    return schedule, pd.DataFrame(rows)


def reconcile(m, holdings, contributions):
    weights = holdings.groupby("execution_date").actual_weight.sum()
    n = holdings.groupby("execution_date").size()
    m["cash_ratio"] = 1 - weights.reindex(m.start_execution, fill_value=0).to_numpy()
    m["holdings_count"] = n.reindex(m.start_execution, fill_value=0).to_numpy()
    assert m.holdings_count.le(engine.SIZE).all()
    assert m.cash_ratio.between(-1e-10, 1 + 1e-10).all()
    np.testing.assert_allclose(m.nav_pre - m.nav_after, m.total_cost, rtol=0, atol=1e-6)
    pnl = contributions.groupby("start_execution").net_pnl.sum()
    np.testing.assert_allclose(m.nav_end - m.nav_pre,
                               pnl.reindex(m.start_execution, fill_value=0), rtol=0, atol=1e-5)
    assert pd.DatetimeIndex(m.start_execution.iloc[1:]).equals(pd.DatetimeIndex(m.end_execution.iloc[:-1]))


def run():
    signal = pd.read_parquet(STAGING / "signal_panel.parquet")
    marks = pd.read_parquet(STAGING / "execution_marks.parquet")
    cal = pd.read_csv(STAGING / "rebalance_calendar.csv", parse_dates=["signal_date", "execution_date", "end_execution"])
    cal = cal.loc[cal.in_screening_book]
    ix = benchmark().loc[FIRST_OPEN:LAST_OPEN]
    refs = pd.DataFrame({"date": ix.index, "nav": ix.official_total_close / ix.total_open.iloc[0]})
    refs.loc[refs.date.eq(LAST_OPEN), "nav"] = ix.total_open.iloc[-1] / ix.total_open.iloc[0]
    mkt = market(marks, ix, signal)
    signal = signal.loc[signal.signal_date.isin(cal.signal_date)].copy()
    _, models = candidates()
    signal = add_scores(signal, models)
    books = []
    all_common = signal.dropna(subset=NAMES)
    strict = signal.dropna(subset=["ABTURN", "ABTURN_strict"])
    datasets = [
        ("native", signal, [*NAMES, *models]),
        ("all_15", all_common, [*NAMES, *models]),
        ("strict_ABTURN_matched", strict, ["ABTURN", "ABTURN_strict"]),
    ]
    for sample, frame, names in datasets:
        for model in names:
            schedule, _ = target_schedule(frame, model, cal)
            availability = frame.loc[frame[model].notna()].groupby("signal_date").size()
            assert list(schedule) == list(cal.execution_date)
            coverage = availability.reindex(cal.signal_date, fill_value=0)
            output = list(map(pd.DataFrame, engine.simulate(schedule, mkt, LAST_OPEN)))
            m, d, _, holdings, pnl = output
            reconcile(m, holdings, pnl)
            assert len(m) == 45 and m.start_execution.iloc[0] == FIRST_OPEN and m.end_execution.iloc[-1] == LAST_OPEN
            assert not np.isnan(m.benchmark_return).any()
            stat = engine.monthly_metrics(m.portfolio_return, m.benchmark_return)
            books.append(dict(
                model=model, sample=sample, position_weights="W0",
                factors="+".join(models.get(model, (model.replace("_strict", ""),))),
                start_open=FIRST_OPEN, terminal_open=LAST_OPEN, planned_periods=45,
                complete_top30_periods=int(coverage.ge(30).sum()),
                eligible_stock_months=int(coverage.sum()), min_candidates=int(coverage.min()),
                average_holdings=m.holdings_count.mean(), average_cash_ratio=m.cash_ratio.mean(),
                **stat, max_drawdown=engine.drawdown(d.nav),
                annual_one_way_turnover=m.turnover_one_way.mean()*12, fees_cny=m.total_cost.sum(),
                mean_fees_bps_nav=(10_000*m.total_cost/m.nav_pre).mean(),
            ))
    r = ix.total_open.reindex(cal.end_execution).to_numpy() / ix.total_open.reindex(cal.execution_date).to_numpy() - 1
    r = pd.Series(r)
    bs = engine.monthly_metrics(r, r)
    for f in ["annual_excess_return", "tracking_error", "information_ratio"]:
        bs[f] = np.nan
    books.append(dict(model="H00300", sample="benchmark", start_open=FIRST_OPEN, terminal_open=LAST_OPEN,
                      planned_periods=45, **bs, max_drawdown=engine.drawdown(refs.nav)))
    csv(pd.DataFrame(books), SCREEN / "screening_portfolio_comparison.csv")


if __name__ == "__main__":
    run()

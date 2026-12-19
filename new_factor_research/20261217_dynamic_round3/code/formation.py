import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RUN = Path(__file__).resolve().parents[1]
BASE2 = RUN.with_name("20261217_15factor_fixed_round2")
sys.path.insert(0, str(BASE2 / "code"))
import run_round2 as v2
from inputs import END, KEY, SNAPSHOT, csv

RESULTS = RUN / "results"
POLICY = json.loads((RUN / "config/protocol.json").read_text(encoding="utf8"))
GROUPS = POLICY["D1"]["groups"]
DEFAULTS = POLICY["D1"]["defaults"]
C28 = POLICY["D2"]["factors"]
D1_FACTORS = [f for group in GROUPS.values() for f in group]
WINDOW = 12
EQUAL = np.full(3, 1 / 3)
STRATEGIES = {"C28": C28}

def monthly_ic(signals, labels, factors, method):
    dates = labels.groupby("signal_date").close_date_1.first()
    staged = signals[KEY + factors].merge(labels[KEY + ["close_return_1"]], on=KEY, validate="one_to_one")
    rows = []
    for signal, g in staged.groupby("signal_date", sort=True):
        q = g.dropna(subset=[*factors, "close_return_1"])
        values = dict.fromkeys(factors, np.nan)
        if len(q) >= 5 and q.close_return_1.nunique() >= 2:
            rank = q[[*factors, "close_return_1"]].rank()
            values = rank[factors].corrwith(rank.close_return_1).to_dict()
        rows.append(dict(signal_date=signal, label_realized=dates.get(signal), sample_stock_months=len(q), **values))
    ic = pd.DataFrame(rows).set_index("signal_date")
    csv(ic.reset_index(), RESULTS / f"{method}_historical_monthly_rank_ic.csv")
    return ic


def window(ic, date, factors):
    known = ic.loc[ic.label_realized.lt(date)].tail(WINDOW)
    assert known.label_realized.lt(date).all()
    ready = len(known) == WINDOW and np.isfinite(known[factors]).all().all()
    return known, ready


def select_d1(signals, ic):
    selected, history, prior = [], [], {}
    for date, g in signals.groupby("signal_date", sort=True):
        known, ready = window(ic, date, D1_FACTORS)
        candidates = known[D1_FACTORS] if ready else known[D1_FACTORS].iloc[:0]
        ratio = candidates.mean() / candidates.std(ddof=1).where(lambda x: x.gt(0))
        for group, factors in GROUPS.items():
            positive = [f for f in factors if np.isfinite(ratio[f]) and ratio[f] > 0 and g[f].notna().any()]
            previous = prior.get(group)
            if positive:
                factor, status = max(positive, key=lambda f: ratio[f]), "positive_icir"
            elif previous is not None and g[previous].notna().any():
                factor, status = previous, "carry_previous"
            else:
                factor, status = DEFAULTS[group], "default_C28"
            prior[group] = factor
            record = dict(signal_date=date, group=group, factor=factor, previous_factor=previous,
                          switched=previous is not None and previous != factor, status=status,
                          window_ready=ready, realized_months=len(known), valid_vectors=known[D1_FACTORS].notna().all(axis=1).sum(),
                          first_training_signal=known.index.min(), last_training_signal=known.index.max(),
                          latest_label=known.label_realized.max())
            selected.append(record)
            for f in factors:
                history.append(dict(**record, candidate=f, candidate_selected=f == factor,
                                    rank_ic_mean=candidates[f].mean(), rank_ic_sd=candidates[f].std(ddof=1),
                                    rank_icir=ratio[f], signal_stocks=g[f].notna().sum()))
    selections = pd.DataFrame(selected)
    csv(selections, RESULTS / "D1_monthly_selections.csv")
    csv(pd.DataFrame(history), RESULTS / "D1_rank_icir_decisions.csv")
    return selections


def solve(mean, cov):
    shrunk = .5 * cov + .5 * np.diag(np.diag(cov))
    scale = max(np.trace(shrunk) / len(mean), 1e-12)
    ridge = max(0., 1e-10 * scale - np.linalg.eigvalsh(shrunk).min())
    regular = shrunk + ridge * np.eye(len(mean))
    if max(mean) <= 0:
        return EQUAL.copy(), shrunk, ridge, "nonpositive_means"


    normalized_mu = mean / max(mean)
    normalized_cov = regular / scale
    start = np.zeros(len(mean))
    start[np.argmax(mean)] = 1.
    opt = minimize(
        lambda x: x @ normalized_cov @ x, start,
        jac=lambda x: 2 * normalized_cov @ x,
        method="SLSQP", bounds=[(0., None)] * len(mean),
        constraints={"type": "eq", "fun": lambda x: normalized_mu @ x - 1.,
                     "jac": lambda x: normalized_mu},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not opt.success or not np.isfinite(opt.x).all() or abs(normalized_mu @ opt.x - 1.) > 1e-7:
        return EQUAL.copy(), shrunk, ridge, "optimizer_failure"
    x = np.maximum(opt.x, 0.)
    raw = x / x.sum()
    return raw, shrunk, ridge, "optimized"


def weight_d2(signals, ic):
    records, covariance, history = [], [], []
    for date in sorted(signals.signal_date.unique()):
        known, ready = window(ic, date, C28)
        if ready:
            mean = known[C28].mean().to_numpy()
            raw_cov = known[C28].cov().to_numpy()
            raw, shrunk, ridge, status = solve(mean, raw_cov)
        else:
            mean = np.full(3, np.nan)
            raw_cov = shrunk = np.full((3, 3), np.nan)
            raw, ridge, status = EQUAL.copy(), 0., "history_insufficient"
        final = .5 * raw + .5 * EQUAL
        np.testing.assert_allclose(final.sum(), 1.)
        assert final.min() >= 1/6 - 1e-12
        for offset, f in enumerate(C28):
            records.append(dict(signal_date=date, factor=f, history_ready=ready, status=status,
                                realized_months=len(known), valid_vectors=known[C28].notna().all(axis=1).sum(),
                                first_training_signal=known.index.min(), last_training_signal=known.index.max(),
                                latest_label=known.label_realized.max(), mean_rank_ic=mean[offset],
                                raw_weight=raw[offset], weight=final[offset], diagonal_ridge=ridge))
            for j, second in enumerate(C28):
                covariance.append(dict(signal_date=date, factor=f, other_factor=second,
                                       covariance=raw_cov[offset,j], covariance_shrunk=shrunk[offset,j],
                                       covariance_regularized=shrunk[offset,j] + (ridge if offset == j else 0.)))
        history.append(known.reset_index().assign(decision_signal=date, training_used=ready))
    weights = pd.DataFrame(records)
    csv(weights, RESULTS / "D2_weights.csv")
    csv(pd.DataFrame(covariance), RESULTS / "D2_covariance.csv")
    csv(pd.concat(history, ignore_index=True), RESULTS / "D2_training_windows.csv")
    return weights


def rsrs():
    src = SNAPSHOT / "index/csi300_index.csv"
    cal = pd.read_csv(SNAPSHOT / "trading_status/calendar.csv", parse_dates=["calendar_date"])
    raw = pd.read_csv(src, usecols=["date", "high", "low"], parse_dates=["date"]).set_index("date", verify_integrity=True)
    raw = raw.loc[:END]
    days = cal.loc[cal.is_trading_day.eq(1) & cal.calendar_date.between(raw.index.min(), END), "calendar_date"]
    index = raw.reindex(pd.DatetimeIndex(days, name="date")).copy()
    valid = (np.isfinite(index.high) & np.isfinite(index.low) & index.low.gt(0) & index.high.ge(index.low))
    high, low = index.high.where(valid), index.low.where(valid)
    lv = low.rolling(18, min_periods=18).var(ddof=1)
    beta = low.rolling(18, min_periods=18).cov(high, ddof=1) / lv.where(lv.gt(0))
    historical = beta.shift(1).rolling(1100, min_periods=1100)
    mean, std = historical.mean(), historical.std(ddof=1)
    z = (beta - mean) / std.where(std.gt(0))
    index = index.assign(valid_high_low=valid, beta=beta, beta_prior_mean=mean, beta_prior_std=std,
                         prior_beta_count=beta.shift(1).rolling(1100, min_periods=1).count(),
                         rsrs_z=z, rsrs_opt=z*beta, ready=z.notna())
    for metric, name in [("rsrs_z", "traditional"), ("rsrs_opt", "optimized")]:
        high_state = index[metric].gt(.7)
        low_state = index[metric].lt(-.7)
        event = pd.Series(np.select([high_state, low_state], [1., 0.], default=np.nan), index=index.index)
        state = event.ffill().fillna(1.).astype(int)
        index[name + "_signal"] = np.select([high_state, low_state], ["increase", "decrease"], default="hold")
        index[name + "_state"] = state
        index[name + "_switch"] = state.ne(state.shift(1, fill_value=1))
    csv(index.reset_index(), RESULTS / "D5_rsrs_daily.csv")
    return index


def form(signal, label):
    choices = select_d1(signal, monthly_ic(signal, label, D1_FACTORS, "D1"))
    weights = weight_d2(signal, monthly_ic(signal, label, C28, "D2"))
    index = rsrs()
    selection = choices.pivot(index="signal_date", columns="group", values="factor")
    weight_matrix = weights.pivot(index="signal_date", columns="factor", values="weight")
    model = v2.add_scores(signal, STRATEGIES)
    dynamic = []
    for date, frame in model.groupby("signal_date", sort=True):
        factors = selection.loc[date].to_list()
        d1 = frame[factors].mean(axis=1, skipna=False)
        d2 = frame[C28].dot(weight_matrix.loc[date, C28])
        dynamic.append(frame.assign(D1=d1, D2=d2))
    ranked = pd.concat(dynamic, ignore_index=True)
    readiness = choices.groupby("signal_date").window_ready.all().rename("D1_ready").to_frame()
    readiness["D2_ready"] = weights.groupby("signal_date").history_ready.all()
    readiness["D5_ready"] = index.ready.reindex(readiness.index).fillna(False)
    readiness["ready_all"] = readiness.all(axis=1)
    daily = index[["traditional_state", "optimized_state", "rsrs_z", "rsrs_opt",
                   "traditional_signal", "optimized_signal"]]
    readiness = readiness.join(daily)
    assert readiness[["traditional_state", "optimized_state"]].notna().all().all()
    readiness["D5-0"] = 1.
    readiness["D5-1"] = np.where(readiness.traditional_state.eq(1), 1., .7)
    readiness["D5-2"] = np.where(readiness.optimized_state.eq(1), 1., .7)
    readiness["D5-3"] = np.where(readiness.optimized_state.eq(1), 1., 0.)
    file = RESULTS / "strategy_signal_states.csv"
    csv(readiness.reset_index(), file)
    ranked.to_parquet(RESULTS / "strategy_signal_scores.parquet", index=False)
    return ranked, readiness

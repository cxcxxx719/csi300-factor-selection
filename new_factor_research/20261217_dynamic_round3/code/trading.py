import numpy as np
import pandas as pd

from formation import RESULTS, v2
import portfolio_engine as engine

LEDGERS = RESULTS / "ledgers"
_COST = {side: engine.fees(side) for side in ("buy", "sell")}


def partial_rebalance(account, market, i, signal, ranked, exposure, trades, holdings):
    """Apply the target equity share to post-fee NAV, reserving slots for unfilled buys."""
    prices = market.open_adj[i]
    date = market.dates[i]
    nav = account.nav()
    frozen = {j for j in account.units if not np.isfinite(prices[j])}
    slots = engine.SIZE - len(frozen)
    locked = sum(account.units[j] * account.prices[j] for j in frozen)
    offered = [j for j in ranked if j not in frozen][:slots]
    allowed = {j for j in offered if np.isfinite(prices[j])}
    planned = {j: account.units.get(j, 0.) * prices[j]
               for j in (set(account.units) | allowed) - frozen}

    def budget(per_slot):
        deltas = [per_slot * (j in allowed) - value for j, value in planned.items()]
        fee = sum(max(d, 0.)*_COST["buy"] + max(-d, 0.)*_COST["sell"] for d in deltas)
        return per_slot * slots + locked + exposure * fee

    upper = max((exposure * nav - locked) / slots, 0.) if slots else 0.
    scale = engine.budget_root(exposure * nav, upper, budget) if upper > 0. and budget(0.) <= exposure*nav else 0.
    turnover = total_fee = 0.
    for j, position in sorted(planned.items(), key=lambda p: ((scale if p[0] in allowed else 0.) >= p[1], p[0])):
        new_value = scale if j in allowed else 0.
        delta = new_value - position
        if abs(delta) <= engine.EPS:
            continue
        side = "buy" if delta > 0. else "sell"
        charge = abs(delta) * _COST[side]
        account.cash -= delta + charge
        account.costs[j] += charge
        turnover += abs(delta)
        total_fee += charge
        if new_value > 0.:
            account.units[j], account.prices[j] = new_value / prices[j], prices[j]
        else:
            account.remove(j)
        trades.append(dict(code=market.codes[j], signal_date=signal, execution_date=date, status="filled",
                           notional=abs(delta)))
    after = account.nav()
    assert account.cash >= -10 * engine.EPS and len(account.units) <= engine.SIZE
    assert np.isclose(after, nav-total_fee, rtol=0, atol=1e-6)
    for j, units in sorted(account.units.items()):
        holdings.append(dict(code=market.codes[j], signal_date=signal, execution_date=date,
                             held_after=True, actual_weight=units*account.prices[j]/after))
    if not frozen and len(allowed)==engine.SIZE:
        assert abs(1 - account.cash/after - exposure) < 1e-8
    return dict(signal_date=signal, nav_pre=nav, nav_after=after, total_cost=total_fee,
                turnover_one_way=turnover/(2*nav))


def run_book(model, signal, cal, ready, market, *, buffer=False, w1=False, exposure_rule=None,
             fixed_targets=None):
    ordered = signal.loc[signal[model].notna()].sort_values(
        ["signal_date", model, "code"], ascending=[True, False, True]
    )
    groups = dict(tuple(ordered.groupby("signal_date", sort=True)))
    orders = cal.set_index("execution_date")
    if fixed_targets is not None:
        fixed_targets = dict(tuple(fixed_targets.groupby("signal_date", sort=True)))
    position = {code: j for j, code in enumerate(market.codes)}
    earliest, terminal = orders.index[0], orders.end_execution.iloc[-1]
    start, stop = market.dates.get_loc(earliest), market.dates.get_loc(terminal)
    account = engine.Account()
    monthly, daily, trades, holdings, contribution, targets = [], [], [], [], [], []
    active = None
    for i in range(start, stop+1):
        day = market.dates[i]
        if day in orders.index or i == stop:
            # The target list uses the book known before seeing execution-opening quotes.
            if day != terminal:
                sig = orders.at[day, "signal_date"]
                g = groups.get(sig, ordered.iloc[:0]).copy()
                g["score_rank"] = np.arange(1, len(g)+1)
                g["retained"] = False
                exposure = float(ready.at[sig, exposure_rule]) if exposure_rule else 1.
                if fixed_targets is not None:
                    roster = fixed_targets[sig].code
                    picked = g.set_index("code", drop=False).loc[roster.to_list()].reset_index(drop=True)
                    picked["retained"] = fixed_targets[sig].retained_before_trade.to_numpy()
                elif buffer:
                    old = {market.codes[j] for j in account.units}
                    retained = g.loc[g.score_rank.le(40) & g.code.isin(old)].copy()
                    retained["retained"] = True
                    picked = pd.concat([retained, g.loc[~g.code.isin(retained.code)].head(engine.SIZE-len(retained))])
                else:
                    picked = g.head(engine.SIZE)
                assert len(picked) == engine.SIZE and len(set(picked.code)) == engine.SIZE
                usable_sigma = picked.sigma_60.gt(0) & picked.valid_returns_60.ge(54) & np.isfinite(picked.sigma_60)
                allocate_w1 = w1 and usable_sigma.all()
                raw = 1. / picked.sigma_60.to_numpy() if allocate_w1 else np.ones(len(picked))
                weights = raw * (exposure / raw.sum())
                ranked = {
                    position[code]: engine.RankedWeight(score, weight) if allocate_w1 else score
                    for code, score, weight in zip(picked.code, picked[model], weights)
                }
                for order, (code, rank, score, weight, retained) in enumerate(
                    zip(picked.code, picked.score_rank, picked[model], weights, picked.retained), start=1
                ):
                    targets.append(dict(signal_date=sig, execution_date=day, code=code, true_rank=rank,
                                        target_priority=order, score=score, target_weight=weight,
                                        retained_before_trade=retained, position_weight_fallback=w1 and not allocate_w1))
            account.mark(market, i, market.open_adj[i])
            if active is not None:
                monthly.append(engine.realize(account, market, start, i, active, contribution))
            if day != terminal:
                trade_start = len(trades)
                units_before = account.units.copy()
                if exposure == 1.:
                    active = engine.rebalance(account, market, i, sig, ranked, _COST, trades, holdings,
                                              weighted=allocate_w1, lots=False)
                else:
                    active = partial_rebalance(account, market, i, sig, ranked, exposure, trades, holdings)
                for trade in trades[trade_start:]:
                    j = position[trade["code"]]
                    difference = account.units.get(j, 0.) - units_before.get(j, 0.)
                    side = "buy" if difference > 0. else "sell"
                    trade.update(side=side, cost=trade["notional"] * _COST[side])
                assert np.isclose(sum(t["cost"] for t in trades[trade_start:]), active["total_cost"], atol=1e-8)
                active.update(target_equity=exposure, actual_equity_after_open=1 - account.cash/active["nav_after"],
                              eligible_stock_count=len(g), buffer_retained=int(picked.retained.sum()),
                              w1_fallback=bool(w1 and not allocate_w1))
                start = i
        if day != terminal:
            account.mark(market, i, market.close_adj[i])
        nav = account.nav()
        daily.append(dict(date=day, nav=nav/engine.INITIAL, actual_equity=1-account.cash/nav,
                          cash=account.cash, names=len(account.units)))
    frames = list(map(pd.DataFrame, [monthly, daily, trades, holdings, contribution, targets]))
    m, d, t, h, p, selections = frames
    assert m.start_execution.tolist() == cal.execution_date.tolist() and m.end_execution.tolist() == cal.end_execution.tolist()
    v2.reconcile(m, h, p)
    np.testing.assert_allclose(m.actual_equity_after_open, 1-m.cash_ratio, atol=1e-10)
    np.testing.assert_allclose((1+m.portfolio_return).prod(), d.nav.iloc[-1], atol=1e-9)
    if buffer:
        assert m.buffer_retained.iloc[0] == 0
        assert selections.loc[selections.retained_before_trade, "true_rank"].le(40).all()
    if fixed_targets is not None:
        for sig, picked in selections.groupby("signal_date"):
            assert picked.code.tolist() == fixed_targets[sig].code.tolist()
    available = m.set_index("signal_date").eligible_stock_count
    return v2.Book(m, d, selections, available, "W1" if w1 else "W0"), t, h, p

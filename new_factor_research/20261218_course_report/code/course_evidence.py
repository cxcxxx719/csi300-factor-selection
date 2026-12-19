from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
LOCKED = RUN.with_name('20261217_final_all_five_w1_handoff')
OUTPUT = RUN / 'evidence'
OUTPUT.mkdir(exist_ok=True)
sys.path.insert(0, str(LOCKED / 'code'))
import core


def predictions(seg, dataset):
    inputs = dataset.merge(seg.labels[core.KEY + ['close_date_1', 'close_return_1']],
                           on=core.KEY, validate='one_to_one')
    model = core.monthly(inputs, 'final_score')
    baseline = core.monthly(inputs, 'RMOM')
    assert model.n.equals(baseline.n)
    valid = model.rank_ic.notna() & baseline.rank_ic.notna()
    model = model.loc[valid]
    baseline = baseline.loc[valid]
    return {**core.v2.predictive_fields(model),
            **{f'rmom_{k}': v for k, v in core.v2.predictive_fields(baseline).items()},
            **core.pair_stats(model, baseline)}


def apply_product_fee(seg, book):
    daily = book.daily[['date', 'nav']].copy()
    elapsed = (daily.date - daily.date.iloc[0]).dt.days / 365.25
    years = len(book.monthly) / 12
    for annual_fee in (0., .006, .008, .012):
        nav = daily.nav * np.exp(-annual_fee * elapsed)
        yield dict(period=seg.period, total_fee_rate=annual_fee, fee_net_return=nav.iloc[-1]-1,
                   fee_net_cagr=nav.iloc[-1]**(1/years)-1, fee_net_max_drawdown=(nav/nav.cummax()-1).min())


def main():
    metrics, years, ic, daily, paired, fee = [], [], [], [], [], []
    for seg in core.segments():
        index = core.v2.benchmark_book(seg.index, seg.cal)
        for scope in core.POOLS:
            candidate = core.pool(seg, scope)
            ic.append(dict(period=seg.period, pool=scope, **predictions(seg, candidate)))
            final = core.open_book(seg, scope, 'final')[0]
            rmom = {}
            for method in ('W0', 'bounded'):
                name = 'RMOM_W0' if method == 'W0' else 'RMOM_W1_cap'
                targets = core.allocation(core.roster(candidate, 'RMOM', seg.cal), method)
                result = core.simulate(seg, candidate, targets, method=method)
                rmom[name] = result[0]
                y, ys = core.comparison_stats(seg, scope, name, result[0])
                metrics.append(y)
                years.extend(ys)
            for name, book in rmom.items():
                assert book.monthly.start_execution.equals(final.monthly.start_execution)
                assert book.monthly.end_execution.equals(final.monthly.end_execution)
                assert book.monthly.benchmark_return.equals(final.monthly.benchmark_return)
                gap = final.monthly.set_index('start_execution').portfolio_return - book.monthly.set_index('start_execution').portfolio_return
                paired.append(dict(period=seg.period, pool=scope, baseline=name,
                                   monthly_wins=int((gap>0).sum()), monthly_obs=len(gap),
                                   **{f'net_gap_{k}': v for k, v in core.original.mean_test(gap).items()}))
            if scope == 'shared_5':
                fee.extend(apply_product_fee(seg, final))
                for name, book in {'final': final, 'H00300': index, **rmom}.items():
                    marks = book.daily[['date', 'nav']].copy()
                    start, end = book.monthly.start_execution.iloc[0], book.monthly.end_execution.iloc[-1]
                    marks = marks.loc[marks.date.between(start, end)].copy()
                    if name == 'H00300':
                        marks['nav'] /= book.monthly.nav_pre.iloc[0]
                    daily.append(marks.assign(period=seg.period, strategy=name))
    for name, rows in [('rmom_portfolio', metrics), ('rmom_years', years), ('paired_rank_ic', ic),
                       ('paired_net_return', paired), ('fee_scenarios', fee),
                       ('benchmark_nav', pd.concat(daily, ignore_index=True))]:
        pd.DataFrame(rows).to_csv(OUTPUT / f'{name}.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()

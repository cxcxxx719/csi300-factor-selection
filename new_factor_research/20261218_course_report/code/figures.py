from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'evidence'
COLORS = {'final': '#14756B', 'RMOM_W1_cap': '#A66026', 'H00300': '#526478'}
LABEL = {'final': '五因子滚动＋限权 W1', 'RMOM_W1_cap': 'RMOM＋限权 W1', 'H00300': '沪深300全收益'}


def main():
    matplotlib.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
                                'axes.unicode_minus': False, 'font.size': 10})
    x = pd.read_csv(ROOT / 'benchmark_nav.csv', parse_dates=['date'])
    for i, (_, part) in enumerate(x.groupby('period', sort=False), start=1):
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.95, 4.6),
                                         gridspec_kw={'height_ratios': [1.3, 1]})
        for name, color in COLORS.items():
            z = part.loc[part.strategy.eq(name)].sort_values('date')
            s = z.nav.reset_index(drop=True)
            dd = s / s.cummax().clip(lower=1) - 1
            for ax, y in [(top, s), (bottom, dd)]:
                ax.plot(z.date, y, color=color, lw=2 if name == 'final' else 1.25, label=LABEL[name])
        top.set_ylabel('单位净值')
        bottom.set_ylabel('日度回撤')
        bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        bottom.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        bottom.set_xlim(part.date.min(), part.date.max())
        for ax in (top, bottom):
            ax.grid(axis='y', lw=.55, color='#D9E2E7')
            ax.set_axisbelow(True)
            ax.spines[['right','top','left']].set_visible(False)
            ax.spines['bottom'].set_color('#BCC8CE')
            ax.tick_params(axis='both', length=0, pad=4)
        top.legend(loc='lower left', bbox_to_anchor=(0, 1.015), frameon=False, ncol=3, fontsize=9)
        fig.subplots_adjust(left=.105, right=.987, bottom=.11, top=.88, hspace=.19)
        fig.savefig(ROOT / f'period_{i}.png', dpi=220, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()

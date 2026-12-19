from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT.with_name('20261217_final_all_five_w1_handoff')
DATA = LOCKED / 'results'
OUT = ROOT / '补充图表'
PERIODS = ['2019–2022', '2023–2025']
PERIOD_LABELS = ['2019—2022 年前期回放', '2023—2025 年最终历史复验']
PERIOD_COLORS = ['#355B80', '#AB622E']
INK, MUTED, GRID = '#1B2D40', '#4D6274', '#DCE5EB'
FACTORS = {
    'RMOM': '残差动量', 'BP': '账面市值比', 'REV20': '20 日反转',
    'CFQ': '现金流利润比', 'CFOM': '现金流收入比',
}
FACTOR_COLORS = ['#255E86', '#A85A2A', '#77496C', '#1D716A', '#60683C']
FACTOR_PATTERNS = ['-', (0, (6, 2)), (0, (1, 2)), (0, (5, 2, 1, 2)), (0, (3, 2))]


def read(name, **options):
    return pd.read_csv(DATA / name, **options)


def setup():
    plt.rcParams.update({
        'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'font.size': 10,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRID,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.unicode_minus': True,
        'svg.fonttype': 'path', 'svg.hashsalt': 'csi300-report-figures',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'mathtext.default': 'regular',
    })


def save(fig, filename, title, description):
    fig.savefig(OUT / f'{filename}.png', dpi=300,
                metadata={'Title': title, 'Description': description})
    fig.savefig(OUT / f'{filename}.svg',
                metadata={'Title': title, 'Description': description, 'Date': None})
    plt.close(fig)


def title(fig, text, left=.07):
    fig.text(left, .955, text, va='top', fontsize=15.5, weight='bold')


def period_legend(fig, left=.07, top=.872, labels=PERIOD_LABELS):
    handles = [Patch(facecolor=c, label=t) for c,t in zip(PERIOD_COLORS,labels)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(left,top), ncol=2,
               frameon=False, borderaxespad=0, handlelength=1.35, columnspacing=2.1,
               fontsize=9.5)


def axis_style(ax, grid):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', length=0, pad=6, labelsize=9)


def pct(value, _=None):
    return f'{value:.0f}%'.replace('-', '−')


def signed_number(value):
    if abs(value) < .005:
        return '0.00'
    return f'{value:+.2f}'.replace('-', '−')


def workflow(config):
    assert list(config['factors']) == list(FACTORS)
    assert read('prediction/fifteen_factor_selection_evidence.csv').factor.nunique() == 15
    fig = plt.figure(figsize=(10.7, 4.5))
    headline = '策略研究流程'
    title(fig, headline)
    ax = fig.add_axes((.07,.07,.86,.78), xlim=(-.025, 3.025), ylim=(.10, 2.90))
    ax.set_axis_off()
    nodes = [
        ((.43,2.52), '15 因子构建与筛选'),
        ((1.50,2.52), '固定组合比较'),
        ((2.57,2.52), 'H5 五因子模型'),
        ((2.57,1.50), '季度滚动评分'),
        ((1.50,1.50), '限权逆波动率配置'),
        ((.43,1.50), '两段历史回测'),
        ((.43,.48), '收益归因'),
        ((1.50,.48), '风险分析'),
        ((2.57,.48), '产品化评估'),
    ]
    width, height = .85, .57
    for (x,y), text in nodes:
        ax.add_patch(FancyBboxPatch((x-width/2,y-height/2),width,height,
            boxstyle='round,pad=0.006,rounding_size=0.025',facecolor='#F3F6F9',edgecolor='#8499AC',lw=.9))
        ax.text(x,y,text,ha='center',va='center',fontsize=11.1)
    for start, end in zip(nodes,nodes[1:]):
        (x,y), (u,v) = start[0],end[0]
        dx,dy = np.sign(u-x),np.sign(v-y)
        offset_x,offset_y = dx*(width/2+.027),dy*(height/2+.025)
        ax.add_patch(FancyArrowPatch((x+offset_x,y+offset_y),(u-offset_x,v-offset_y),
            arrowstyle='-|>',mutation_scale=13,color='#627B8D',linewidth=1.1,shrinkA=0,shrinkB=0))
    save(fig,'图1_策略研究流程',headline,'冻结策略从候选因子筛选到产品化评估的研究步骤。')


def optimization(perf):
    fig, axes = plt.subplots(2,2,figsize=(11.3,6.6))
    fig.subplots_adjust(left=.167,right=.952,bottom=.092,top=.732,wspace=.20,hspace=.47)
    headline = '评分与持仓方案对比'
    title(fig,headline)
    period_legend(fig)
    left = .167
    for col,label in enumerate(['扣费年化净收益（%）','日度最大回撤（%）']):
        pos = axes[0,col].get_position()
        fig.text((pos.x0+pos.x1)/2,.803,label,ha='center',fontsize=11.2,weight='bold')
    layer_defs = [
        ('评分层（固定限权 W1）', ['固定等权评分','季度滚动评分'], ['H5_bounded','final']),
        ('持仓层（同一滚动评分名单）', ['股票等权','原 W1','限权 W1'],
         ['rolling_W0','rolling_W1','final']),
    ]
    for row, (layer, labels, strategies) in enumerate(layer_defs):
        pos = axes[row,0].get_position()
        fig.text(left,pos.y1+.027,layer,fontsize=10.3,weight='bold')
        y = np.arange(len(labels))
        for col,key in enumerate(['annual_return','max_drawdown']):
            ax = axes[row,col]
            axis_style(ax,'x')
            ax.axvline(0,color='#8195A5',lw=.8)
            ax.set_yticks(y,labels if col==0 else ['']*len(labels))
            ax.set_ylim(len(labels)-.49,-.51)
            ax.set_xlim((0,22) if col==0 else (-22,0))
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_major_formatter(FuncFormatter(pct))
            for i,(period,color) in enumerate(zip(PERIODS,PERIOD_COLORS)):
                values = [100*perf.at[(period,strategy),key] for strategy in strategies]
                centers = y+(-.16 if i==0 else .16)
                ax.barh(centers,values,height=.26,color=color,zorder=3)
                for center,value in zip(centers,values):
                    ax.text(value + (.36 if col==0 else -.36), center,
                            f'{value:.2f}%'.replace('-', '−'),
                            ha='left' if col==0 else 'right',va='center',fontsize=8.8, color=color)
    save(fig,'图2_双层模型优化对比',headline,'固定持仓配置检验评分，以及固定滚动评分和选股名单检验持仓配置。')


def carino(perf):
    headline = 'Carino 累计净收益归因'
    components = list(FACTORS) + ['intercept','residual','uncovered','cash','trading_cost']
    labels = [*FACTORS.values(),'截距','个股残差','未覆盖持仓','现金','交易费用']
    parts = read('attribution/carino_summary.csv').query("measure == 'net'").pivot(
        index='component',columns='period',values='linked_cumulative').loc[components,PERIODS]
    reconciled = read('attribution/carino_reconciliation.csv').query("measure == 'net'").set_index('period')
    totals = parts.sum()
    np.testing.assert_allclose(totals, reconciled.loc[PERIODS,'book_total'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(totals, [perf.at[(t,'final'),'cumulative_return'] for t in PERIODS], atol=1e-12, rtol=0)
    fig, ax = plt.subplots(figsize=(10.7,6.85))
    fig.subplots_adjust(left=.153,right=.951,bottom=.116,top=.804)
    title(fig,headline)
    labels_with_totals = [f"{period.replace('–', '—')} 年（累计净收益 {totals[period]:.2%}）"
                          for period in PERIODS]
    period_legend(fig,labels=labels_with_totals)
    y = np.arange(len(components))
    axis_style(ax,'x')
    ax.axvline(0,color='#8397A5',lw=.8)
    ax.axhline(4.5,color=GRID,lw=.75)
    ax.set_yticks(y,labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(-9.8,37)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel('累计净收益贡献（百分点）',labelpad=8)
    for i,(period,color) in enumerate(zip(PERIODS,PERIOD_COLORS)):
        values = parts[period].to_numpy()*100
        centers = y+(-.172 if i==0 else .172)
        ax.barh(centers,values,height=.28,color=color,zorder=3)
        for value,center in zip(values,centers):
            ax.text(value+(.30 if value>=0 else -.30),center,signed_number(value),
                    ha='left' if value>=0 else 'right',va='center',fontsize=9.1,color=color)
    save(fig,'图3_Carino累计净收益归因',headline,'五个因子及截距、残差、未覆盖持仓、现金和交易费用对累计净收益的贡献。')


def factor_weights_and_shapley(config):
    headline = '季度评分权重与夏普利贡献'
    w = read('prediction/locked_factor_weights.csv',parse_dates=['signal_date'])
    w = w.loc[w.signal_date.between('2019-02-28','2025-10-31')].pivot(
        index='signal_date',columns='factor',values='weight').loc[:,list(FACTORS)]
    assert len(w) and w.notna().all().all()
    np.testing.assert_allclose(w.sum(axis=1),1.,atol=1e-12,rtol=0)
    raw = read('attribution/shapley.csv').query("metric == 'annual_return'")
    s = raw.pivot(index='factor',columns='period',values='shapley').loc[list(FACTORS),PERIODS]
    np.testing.assert_allclose(s.sum(),raw.groupby('period').full_minus_empty.first().loc[PERIODS],atol=1e-12,rtol=0)
    fig,(top,bottom) = plt.subplots(2,1,figsize=(11.0,6.95),gridspec_kw={'height_ratios':[1.2,1.]})
    fig.subplots_adjust(left=.102,right=.959,bottom=.142,top=.805,hspace=.56)
    title(fig,headline)
    weights_legend = []
    for f,c,line in zip(FACTORS,FACTOR_COLORS,FACTOR_PATTERNS):
        top.step(w.index,100*w[f],where='post',linewidth=1.65,color=c,linestyle=line)
        weights_legend.append(Line2D([],[],color=c,linestyle=line,linewidth=1.65,label=FACTORS[f]))
    neutral = 100*config['scoring']['neutral']
    top.axhline(neutral,color='#748491',linewidth=.9,linestyle=(0,(2,2)),zorder=1)
    weights_legend.append(Line2D([],[],color='#748491',linestyle=(0,(2,2)),linewidth=.9,label='等权参考线'))
    fig.legend(handles=weights_legend,loc='upper left',bbox_to_anchor=(.102,.868),ncol=6,frameon=False,
               fontsize=8.9,borderaxespad=0,columnspacing=1.3,handlelength=1.9)
    top.set_ylabel('评分权重（%）',labelpad=7)
    top.set_xlabel('月末信号日期',labelpad=5)
    top.set_xlim(w.index.min(),w.index.max())
    top.set_ylim(11,29)
    top.yaxis.set_major_locator(MultipleLocator(4))
    top.yaxis.set_major_formatter(FuncFormatter(pct))
    top.xaxis.set_major_locator(mdates.YearLocator())
    top.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    bottom.set_title('相对随机选股空集',loc='left',fontsize=10.5,weight='bold',pad=8)
    bottom.axhline(0,color='#8295A4',linewidth=.8)
    x = np.arange(len(FACTORS))
    for i,(period,color) in enumerate(zip(PERIODS,PERIOD_COLORS)):
        positions = x+(-.17 if i==0 else .17)
        values = s[period].to_numpy()*100
        bottom.bar(positions,values,width=.31,color=color,label=PERIOD_LABELS[i],zorder=3)
        for xx,value in zip(positions,values):
            bottom.text(xx,value+(.21 if value>=0 else -.21),signed_number(value),ha='center',
                        va='bottom' if value>=0 else 'top',fontsize=8.6,color=color)
    bottom.set_xticks(x,list(FACTORS.values()))
    bottom.set_ylabel('年化净收益贡献（百分点）',labelpad=7)
    bottom.set_ylim(-6.2,9.1)
    bottom.yaxis.set_major_locator(MultipleLocator(3))
    bottom.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=2,frameon=False,
                  fontsize=9.1,handlelength=1.4,columnspacing=2.2)
    axis_style(top,'y')
    axis_style(bottom,'y')
    save(fig,'图4_季度评分权重与Shapley贡献',headline,'原季度评分权重与年化净收益夏普利归因的中文版本。')


def main():
    OUT.mkdir(exist_ok=True)
    setup()
    config = json.loads((LOCKED / 'config/model_lock.json').read_text(encoding='utf-8'))
    perf = read('performance.csv').query("pool == 'shared_5'").set_index(['period','strategy'],verify_integrity=True)
    for phase,(start,end,count) in config['periods'].items():
        g = perf.loc[phase]
        assert g.start_open.eq(start).all() and g.end_open.eq(end).all() and g.periods.eq(count).all()
    workflow(config)
    optimization(perf)
    carino(perf)
    factor_weights_and_shapley(config)


if __name__ == '__main__':
    main()

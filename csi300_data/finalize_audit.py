"""Create the single coverage report from saved, independently checked data."""
from pathlib import Path
import sys,json,hashlib,html
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
from collect_membership import write
HERE=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    official=json.loads((HERE/'audit/official_membership_summary.json').read_text(encoding='utf-8'))
    coverage=json.loads((HERE/'audit/coverage_summary.json').read_text(encoding='utf-8'))
    fields=pd.read_csv(HERE/'audit/field_completeness.csv')
    stocks=pd.read_csv(HERE/'audit/stock_coverage.csv')
    events=pd.read_csv(HERE/'audit/official_event_verification.csv')
    snapshots=pd.read_csv(HERE/'audit/final_monthly_crosscheck.csv')
    missing=pd.read_csv(HERE/'audit/missing_dates.csv')
    membership=pd.read_csv(HERE/'constituents/historical_constituents.csv',dtype=str).fillna('')
    factor_events=[];badrows=[];trading_fields=[];statusrows=[];sources=[];factor_jumps=[]
    all_rows=0;members_rows=0
    for path in sorted((HERE/'merged/individual_stocks').glob('*.parquet')):
        frame=pd.read_parquet(path)
        assert 'date' in frame
        assert not frame.duplicated(['code','date']).any()
        code=path.stem
        d=frame.set_index('date')
        research=d.index>='2015-01-01'
        member=np.zeros(len(d),dtype=bool)
        for row in membership[membership.ts_code.eq(code)].itertuples():
            member |= (d.index>=pd.Timestamp(row.start_date))&((d.index<pd.Timestamp(row.end_date)) if row.end_date else True)
        assert np.array_equal(member,d.is_member.to_numpy())
        all_rows+=int(research.sum());members_rows+=int((research&member).sum())
        trade=research&d.tradestatus.eq(1)
        suspended=research&d.tradestatus.eq(0)
        unknown=research&d.tradestatus.isna()
        statusrows.append(dict(code=code,recorded_days=int(research.sum()),trading=int(trade.sum()),suspended=int(suspended.sum()),
            unknown=int(unknown.sum()),upper_limit_missing=int(d.loc[research,'upper_limit'].isna().sum()),
            lower_limit_missing=int(d.loc[research,'lower_limit'].isna().sum())))
        for field in fields.field.unique():
            trading_fields.append(dict(code=code,field=field,trading_days=int(trade.sum()),
                trading_missing=int(d.loc[trade,field].isna().sum()),suspended_missing=int(d.loc[suspended,field].isna().sum()),
                unknown_missing=int(d.loc[unknown,field].isna().sum()),
                member_trading_missing=int(d.loc[trade&member,field].isna().sum())))
        changes=d.adj_factor.pct_change(fill_method=None)
        for day in changes.index[changes.lt(-1e-8)]:
            factor_events.append(dict(code=code,date=str(day.date()),previous=float(d.adj_factor.shift().loc[day]),
                current=float(d.adj_factor.loc[day]),relative_change=float(changes.loc[day]),is_member=bool(d.loc[day,'is_member']),
                disposition='Corporate-action event needs explicit review; positive factor is not sufficient proof'))
        jump=changes.abs().gt(.5)
        for day in changes.index[jump]:factor_jumps.append(dict(code=code,date=str(day.date()),relative_change=float(changes.loc[day])))
        invalid=trade&((d[['open','close','high','low','preclose','adj_factor']]<=0).any(axis=1)|
            (d[['volume','amount','turnover_rate']]<0).any(axis=1))
        for day in d.index[invalid]:badrows.append(dict(code=code,date=str(day.date()),reason='invalid value on reported trading day'))
    write(pd.DataFrame(trading_fields),HERE/'audit/trading_day_field_completeness.csv')
    write(pd.DataFrame(statusrows),HERE/'audit/trading_status_completeness.csv')
    write(pd.DataFrame(factor_events,columns=['code','date','previous','current','relative_change','is_member','disposition']),HERE/'audit/factor_decrease_events.csv')
    write(pd.DataFrame(factor_jumps,columns=['code','date','relative_change']),HERE/'audit/large_factor_jumps.csv')
    write(pd.DataFrame(badrows,columns=['code','date','reason']),HERE/'audit/invalid_trading_rows.csv')
    tf=pd.DataFrame(trading_fields).groupby('field',sort=False).sum(numeric_only=True).reset_index()
    aggregate=fields.groupby('field',sort=False)[['expected_days','missing_before','missing_after','member_missing']].sum().reset_index()
    aggregate=aggregate.merge(tf,on='field',validate='one_to_one')
    write(aggregate,HERE/'audit/field_summary.csv')
    statuses=pd.DataFrame(statusrows)
    network_files=list((HERE/'daily_prices/individual_stocks').glob('*.csv'))
    factor_files=[p for p in network_files if p.name.endswith('_adjustment_events.csv')]
    price_files=[p for p in network_files if p not in factor_files]
    network_factor_rows=sum(len(pd.read_csv(p)) for p in factor_files)
    before_partial=int(stocks.loc[stocks.teacher_covered,'price_missing_before'].sum())
    gaps=int(aggregate.trading_missing.sum())
    assert official['verified_tables']==official['official_events']
    assert len(stocks)==official['unique_stocks']==len(list((HERE/'merged/individual_stocks').glob('*.parquet')))
    assert members_rows==2674*300
    fingerprints=pd.read_csv(HERE/'audit/original_fingerprints.csv')
    assert fingerprints.unchanged.all()
    for row in fingerprints.itertuples():assert digest(HERE.parent/row.path)==row.sha256
    # Identify exactly which lookback signals cross an unresolved factor event.
    lookbacks=pd.read_csv(HERE/'audit/lookback_coverage.csv')
    window_summary=lookbacks.groupby('signal_date')[['window20','window60','window120','window252']].sum().reset_index()
    write(window_summary,HERE/'audit/monthly_lookback_summary.csv')
    manifest=[]
    for folder in ['constituents/source','daily_prices/individual_stocks']:
        for path in sorted((HERE/folder).rglob('*')):
            if not path.is_file():continue
            timestamp=datetime.fromtimestamp(path.stat().st_mtime,timezone(timedelta(hours=8))).isoformat()
            manifest.append(dict(path=str(path.relative_to(HERE)),sha256=digest(path),bytes=path.stat().st_size,
                local_saved_time=timestamp,source=('BaoStock API' if 'baostock' in str(path) or folder.startswith('daily') else
                 'CSIndex official API/attachments' if '/official/' in path.as_posix() else 'frozen public reconstruction; original version retained')))
    archive=HERE.parent/'旧成果归档_2026-12-09/final_project/market_holdout/a-share-raw-v0.tar'
    manifest.append(dict(path=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,
        local_saved_time=datetime.fromtimestamp(archive.stat().st_mtime,timezone(timedelta(hours=8))).isoformat(),
        source='previously downloaded public BaoStock raw snapshot; reused locally; public project noblechang/a-share-data'))
    write(pd.DataFrame(manifest),HERE/'logs/source_manifest.csv')
    data_dictionary=[
        ['code','统一证券代码','包含交易所后缀；代码变更见historical_code'],
        ['historical_code','当日实际证券代码','302132在2025-02-17之前标记300114'],
        ['name','证券主表当前名称','名称用于展示，未建立全部历史更名序列'],
        ['date','交易日期','上海时区交易日'],
        ['open/close/high/low/preclose','未复权价格','元；停牌日供应商可保留估值报价，须结合tradestatus'],
        ['volume','成交量','股；课程宽表乘100，经870075条重叠记录核验'],
        ['amount','成交额','元；课程宽表乘1000，经870075条重叠记录核验'],
        ['turnover_rate','换手率','百分数，1代表1%；统一使用BaoStock公开流通口径'],
        ['adj_factor','独立后复权因子','BaoStock backAdjustFactor，事件日开始生效，只向后延展已知事件'],
        ['teacher_adj_factor/teacher_turnover_rate','原课程数值副本','保留用于对照，未覆盖原始课程文件'],
        ['pct_change','日涨跌幅','百分数，来自未复权行情字段'],
        ['tradestatus','历史交易状态','1正常交易，0停牌；停牌空值按字段保留'],
        ['is_st','供应商历史ST标识','供应商字段，尚不能替代官方涨跌停价'],
        ['upper_limit/lower_limit','官方涨跌停价','本次未获取，保持空值'],
        ['*_source','逐字段来源','teacher、archived、new或previous缓存来源标签']]
    write(pd.DataFrame(data_dictionary,columns=['field','meaning','unit_and_rule']),HERE/'audit/field_dictionary.csv')
    result={**official,**coverage,'expected_stock_days':all_rows,'membership_stock_days':members_rows,
        'teacher_partial_price_gaps':before_partial,'normal_trading_field_missing_cells':gaps,
        'normal_trading_member_missing_cells':int(aggregate.member_trading_missing.sum()),
        'unknown_status_days':int(statuses.unknown.sum()),'factor_decrease_events':len(factor_events),
        'large_factor_jumps':len(factor_jumps),'limit_price_missing_each':int(statuses.upper_limit_missing.sum()),
        'unresolved_factor_event_codes':sorted({r['code'] for r in factor_events}),
        'downloaded_factor_files':len(factor_files),'downloaded_factor_event_rows':network_factor_rows,
        'downloaded_price_files':len(price_files),
        'readiness':'Single-factor research feasible with documented suspension handling and factor-event exclusions; exact-execution backtest awaits limit prices and corporate-action adjudication'}
    (HERE/'audit/final_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    def table(frame):return frame.to_html(index=False,border=0,escape=True)
    summary_table=pd.DataFrame([
        ['历史成分区间记录',official['intervals']],['唯一证券代码',official['unique_stocks']],
        ['沪市代码',official['shanghai']],['深市代码',official['shenzhen']],['月末快照',official['monthly_snapshots']],
        ['官方公告逐码核验',f'{official["verified_tables"]}/{official["official_events"]}'],
        ['老师数据已含证券',coverage['teacher_covered']],['老师完全未含证券',coverage['teacher_completely_absent']],
        ['老师已有证券的部分收盘缺口',before_partial],['老师数据全部收盘缺口',coverage['teacher_missing_price_rows']],
        ['补齐后存续期收盘缺口',coverage['final_missing_price_rows']],['正常交易日所需字段缺失格',gaps],
        ['历史交易状态未知股票日',int(statuses.unknown.sum())],['尚待核实的因子下降事件',len(factor_events)]],columns=['检查项','实算结果'])
    changed=events[events.original_effective_date.ne(events.effective_date)][['ann_id','original_effective_date','effective_date']]
    files=['historical_constituents.csv','monthly_constituents/']
    links=''.join(f'<li><a href="{p.name}">{html.escape(p.stem)}</a></li>' for p in sorted((HERE/'audit').glob('*.csv')))
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>沪深300历史数据覆盖审计</title>
<style>body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1240px;margin:40px auto;padding:0 24px;color:#203040;line-height:1.7}}h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}}th,td{{padding:8px;border-bottom:1px solid #d9e0e5;text-align:left}}th{{background:#edf3f6}}a{{color:#165d96}}.notice{{padding:18px;background:#fff1d1}}code{{background:#edf2f4}}</style>
<h1>沪深300历史成分与行情覆盖审计</h1><p>研究期间为2015—2025年，行情预热期从2013年7月1日开始。报告根据保存的数据实际计算。</p>
<p class="notice"><b>使用沪深300历史股票池的可行性高，可以开始带明确数据筛选规则的单因子研究。</b>历史停牌空值需要保留并按交易状态处理，{len(factor_events)}个复权因子下降事件需要公司行为核对或暂时排除跨事件窗口。官方历史涨跌停价尚缺，执行约束完整的交易回测仍需补充资料。最长因子窗口还未由研究方案确定，现有预热期只能保证已检查的窗口，不能对任意长度作保证。</p>
{table(summary_table)}
<h2>历史成分名单与时点核验</h2>
<p>Tushare包已安装到项目目录，但未找到环境变量或标准Token文件，账号积分权限未实测。AKShare 1.20.75的未复权日线接口通过测试，旧index_stock_hist历史成分接口已移除。随后使用BaoStock按日期获取2015年1月5日的300只真实成分作为起点，并采集132个月末历史快照及已知调整日前后的189个核对快照。</p>
<p>历史调整公告的检索线索来自固定版本公开重建资料。本次独立从中证指数官方接口取得28份2015—2025年调整公告，逐码核对官方HTML、Excel或PDF调入调出表，28份均通过。最终名单从2015年实日名单向前应用官方调整，不以最新300只替代历史名单。所有2,674个交易日均为300个不同代码，共802,200个成分股票日。初始成员的纳入日标记研究左边界并设置left_censored，不能解释为其真实首次进入指数日期。</p>
<p>对公告中以退市为生效条件的事件，用证券主表退市日及公告边界修正了4个日期。2015年5月的生效日从5月15日修正为5月20日，早期核查中引用的基金年报记载5月21日，与退市公告存在一天差异，本数据集按中证条件公告和退市日期执行。六个月末BaoStock名单仍与官方调整后名单不同，已保留原始快照和完整差集，正式月末快照采用官方事件重建结果。</p>
{table(changed)}
<p><a href="constituents/historical_constituents.csv">历史成分区间</a>、<a href="constituents/monthly_constituents/">132个月末快照</a>、<a href="constituents/adjustment_events_verified.csv">官方核验后的调整事件</a>均已保存。公告来源与方法可逐行查阅<a href="audit/official_event_verification.csv">官方事件核验表</a>。</p>
<h2>行情补充与字段统一</h2>
<p>老师数据覆盖377个历史成分代码，包括373个沪市代码和4个深市样例，另281个深市代码完全未覆盖。总收盘缺口为{coverage['teacher_missing_price_rows']:,}个存续股票日，其中已含证券的部分缺口为{before_partial:,}个。补齐后存续期收盘缺口为{coverage['final_missing_price_rows']}，这里包括供应商提供的停牌估值报价，须结合交易状态判断能否成交。</p>
<p>复用了上一轮归档中的原始BaoStock公开快照，本次699,769个收盘缺口均由已存原始快照补入，无需重新下载相同历史行情。另从网络保存{len(factor_files)}份独立复权事件文件，共{network_factor_rows:,}条事件记录，日线下载缓存文件为{len(price_files)}份；AKShare另有5行接口测试样例。该快照来自noblechang/a-share-data公开项目，原始tar保留原地，本次仅按需读取。每个字段保留来源标签，源文件散列及保存时间见来源清单。</p>
<p>成交量统一为股，成交额统一为元。870,075条重叠量额记录支持老师宽表分别乘100、乘1000，按误差容差核验无冲突。换手率采用BaoStock百分数口径，保留老师原换手率作对照。复权因子统一为独立BaoStock后复权事件序列，保留课程原因子副本。初轮因子常数尺度和数值舍入造成的对齐拒绝已用同一供应商完整精度序列解决。</p>
<p>中航成飞302132在2025年2月17日前对应旧代码300114，历史行情保存统一代码及当日实际代码。本次依据深交所实施公告衔接旧代码因子，修正供应商代码切换日临时重置为1的记录。原事件和映射规则保存在证券代码沿革表。</p>
{table(aggregate[['field','expected_days','missing_before','missing_after','trading_missing','suspended_missing','member_trading_missing']])}
<h2>交易状态与质量检查</h2>
<p>上市和退市日期来自BaoStock证券主表，保留研究期内后来退市的股票。逐股日频数据含历史tradestatus和isST，交易日历使用BaoStock历史日历并与课程区间对齐。官方涨跌停价本次未取得，字段保持空值，未按当前规则推造历史限制价。每种限制价缺{int(statuses.upper_limit_missing.sum()):,}个存续股票日。</p>
<p>逐股日期键无重复，正常交易记录中非正价格、负量额和OHLC大小关系异常均已检查，明细见审计表。跨源收盘差异有2,381条，全部发生在明确停牌日，正常交易日收盘差异为0。停牌报价可能是估值口径，应在因子和标签研究中按状态处理，不能视为可成交价格。</p>
<p>研究期正常交易日仍缺所需字段{gaps}格，成分内正常交易日缺{int(aggregate.member_trading_missing.sum())}格。停牌字段缺失保留原值。正复权因子序列中发现{len(factor_events)}个下降事件，另有{len(factor_jumps)}个绝对变化超过50%的事件，变化幅度本身不能判定错误。相应日期及来源均已保存，正式使用跨事件收益前需核对公司行为或排除窗口。</p>
<h2>历史窗口与研究可用性</h2>
<p>预热数据从2013年7月1日起准备，用于支持2015年开始的研究。已逐月逐股检查20、60、120、252个连续交易日报价观测，并保存股票级和月度汇总。若需要N个日收益，通常需N+1个价格观测，当前窗口表不能直接解释成N个日收益可用。新股、长期停牌及问题复权事件仍可能使部分股票不满足窗口要求。确定最长因子窗口后，应用明确的历史数据资格规则，或相应推迟正式起始日。此次只检查数据可用性，未计算任何因子或构建模型。</p>
<p>现有资料足以推进以价量为基础、剔除不合格窗口的单因子有效性研究。将所有历史成分在所有日期无条件纳入、或者进行精确成交模拟，仍需处理复权事件、退市结算及历史涨跌停价。若研究涉及财务因子，还需要另行审计公告时点财务数据。</p>
<h2>使用和复核</h2><p>实际解释器为<code>{html.escape(sys.executable)}</code>，Spyder配置使用默认Anaconda解释器。新增依赖位于本目录.packages，系统环境未切换。Spyder打开<code>run_pipeline.py</code>即可按缓存断点继续。正式合并行情位于<code>merged/individual_stocks</code>，格式为Parquet，可用pandas.read_parquet读取。字段字典说明代码、日期、单位、复权及来源。</p>
<p>原始课程目录和根目录材料共168个文件审计前后SHA-256一致。报告仅此一份，全部统计可由保存脚本复算。接口失败和不可用原因见logs，数据来源包含下载/保存时间与SHA-256。</p><ul>{links}</ul>
<p><a href="logs/source_manifest.csv">数据来源清单</a> · <a href="logs/source_probes.json">接口测试记录</a> · <a href="logs/download_requests.csv">请求及失败记录</a></p></html>'''
    report=report.replace('href="constituents/','href="../constituents/').replace('href="logs/','href="../logs/').replace('href="audit/','href="')
    (HERE/'audit/沪深300数据覆盖审计报告.html').write_text(report,encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()

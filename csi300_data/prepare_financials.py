"""Export raw financial responses and disclosure-date candidates, with PIT gates."""
from pathlib import Path
import sys,json,sqlite3,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent;OUT=BASE/'financial_data'
METRICS={'profit':['roeAvg','netProfit'],'cash_flow':['CFOToNP','CFOToOR','CFOToGr'],
         'growth':['YOYPNI','YOYNI','YOYEPSBasic','YOYEquity']}

def save(frame,name):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig')

def main():
    master=pd.read_csv(BASE/'trading_status/security_master.csv',dtype=str).fillna('')
    master['canonical']=master.code.str[3:]+master.code.str[:2].str.upper().map(lambda v:'.'+v)
    meta=master.drop_duplicates('canonical').set_index('canonical')
    codes=sorted(pd.read_csv(BASE/'constituents/historical_constituents.csv',dtype=str).ts_code.unique())
    db=sqlite3.connect(OUT/'raw_api.sqlite')
    requests=pd.read_sql_query('SELECT kind,canonical,api_code,year,quarter,fetched_at,status,error,json_array_length(rows_json) as rows FROM responses',db)
    save(requests,'request_status.csv');save(requests[requests.status.ne('ok')],'failures.csv')
    history_exists=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='response_history'").fetchone()
    if history_exists:
        history=pd.read_sql_query('SELECT kind,canonical,api_code,year,quarter,fetched_at,status,error FROM response_history',db)
        save(history,'request_retry_history.csv')
    normalized={};schema=[];pbparts=[]
    for kind in ['profit','cash_flow','growth','dupont','pb']:
        rows=[]
        for code,api_code,year,q,fields_json,rows_json,fetched in db.execute('SELECT canonical,api_code,year,quarter,fields_json,rows_json,fetched_at FROM responses WHERE kind=? AND status="ok"',(kind,)):
            fields=json.loads(fields_json)
            for values in json.loads(rows_json):
                record=dict(zip(fields,values))
                record.update(canonical_code=code,request_api_code=api_code,request_year=year,request_quarter=q,source='BaoStock '+kind,retrieved_at=fetched)
                rows.append(record)
        frame=pd.DataFrame(rows)
        if frame.empty:
            normalized[kind]=frame
            save(pd.DataFrame(columns=['canonical_code']),'raw/'+kind+'.csv');continue
        save(frame,'raw/'+kind+'.csv')
        schema.extend(dict(dataset=kind,field=field,dtype='raw API string',rule='Raw response preserved; blank remains blank') for field in fields)
        if kind=='pb':
            frame['date']=pd.to_datetime(frame.date,errors='coerce')
            frame['pb_value']=pd.to_numeric(frame.pbMRQ,errors='coerce')
            frame['BP_candidate']=1/frame.pb_value.where(frame.pb_value.gt(0))
            frame['pb_missing']=frame.pb_value.isna();frame['pb_nonpositive']=frame.pb_value.le(0)
            frame['pit_version_status']='historical_daily_valuation_version_unverified'
            frame['BP_strict_pit_value']=np.nan
            save(frame[frame.pb_missing|frame.pb_nonpositive],'pb_invalid_or_missing.csv')
            frame.to_parquet(OUT/'pb_daily_candidates.parquet',index=False)
            normalized[kind]=frame;continue
        frame['report_date']=pd.to_datetime(frame.statDate,errors='coerce')
        frame['disclosure_date']=pd.to_datetime(frame.pubDate,errors='coerce')
        expected=pd.PeriodIndex(year=frame.request_year,quarter=frame.request_quarter,freq='Q').end_time.normalize()
        frame['request_report_period_mismatch']=frame.report_date.ne(expected)
        frame['pit_version_status']='current_supplier_version_first_disclosure_value_unverified'
        frame['disclosure_before_report']=frame.disclosure_date.lt(frame.report_date)
        frame['publication_after_research_end']=frame.disclosure_date.gt('2025-12-31')
        frame['duplicate_report_record']=frame.duplicated(['canonical_code','statDate','pubDate'],keep=False)
        for field in METRICS.get(kind,['dupontROE']):
            if field in frame:frame[field+'_numeric']=pd.to_numeric(frame[field],errors='coerce')
        frame.to_parquet(OUT/f'{kind}_normalized.parquet',index=False)
        normalized[kind]=frame
        save(frame[frame.disclosure_date.isna()|frame.report_date.isna()|frame.disclosure_before_report|frame.duplicate_report_record|frame.request_report_period_mismatch],f'{kind}_anomalies.csv')
    db.close()
    save(pd.DataFrame(schema),'raw_field_dictionary.csv')
    field_coverage=[]
    for kind,metrics in METRICS.items():
        frame=normalized[kind]
        if frame.empty:continue
        for (year,q),part in frame.groupby(['request_year','request_quarter']):
            for metric in metrics:
                field_coverage.append(dict(dataset=kind,year=year,quarter=q,field=metric,records=len(part),
                    nonmissing=int(part[metric+'_numeric'].notna().sum()),securities=int(part.loc[part[metric+'_numeric'].notna(),'canonical_code'].nunique())))
    save(pd.DataFrame(field_coverage),'field_coverage_year_quarter.csv')
    coverage=[]
    request_groups={key:part for key,part in requests.groupby(['kind','canonical','year','quarter'])}
    for kind in ['profit','cash_flow','growth']:
        for code in codes:
            for year in range(2012,2026):
                for q in [1,2,3,4]:
                    req=request_groups.get((kind,code,year,q),requests.iloc[:0])
                    listed=meta.loc[code,'ipoDate'] if code in meta.index else ''
                    end=meta.loc[code,'outDate'] if code in meta.index else ''
                    period=pd.Period(year=year,quarter=q,freq='Q').end_time.normalize()
                    rows=int(req.loc[req.status.eq('ok'),'rows'].sum())
                    status='request_failed' if req.status.eq('error').any() else 'not_queried' if req.empty else 'returned' if rows else 'empty_response'
                    coverage.append(dict(dataset=kind,code=code,year=year,quarter=q,statDate=str(period.date()),records=rows,status=status,
                        before_listing=bool(listed and period<pd.Timestamp(listed)),after_delisting=bool(end and period>=pd.Timestamp(end))))
    coverage=pd.DataFrame(coverage);save(coverage,'coverage_stock_year_quarter.csv')
    save(coverage.groupby(['dataset','year','quarter']).agg(stocks=('code','size'),records=('records','sum'),
        stocks_with_records=('records',lambda x:int(x.gt(0).sum())),empty_or_missing=('records',lambda x:int(x.eq(0).sum()))).reset_index(),'coverage_year_quarter.csv')
    save(coverage.groupby(['dataset','code']).agg(quarters=('quarter','size'),quarters_with_records=('records',lambda x:int(x.gt(0).sum())),records=('records','sum')).reset_index(),'coverage_by_stock.csv')
    save(coverage[coverage.status.ne('returned')],'missing_quarters.csv')
    # Quality flags are diagnostics only. No raw financial record is removed.
    profit=normalized['profit'];cash=normalized['cash_flow']
    if not profit.empty and not cash.empty:
        reference=profit.sort_values(['disclosure_date','retrieved_at']).drop_duplicates(['canonical_code','statDate'],keep='last')
        quality=cash.merge(reference[['canonical_code','statDate','pubDate','netProfit_numeric']],on=['canonical_code','statDate'],how='left',suffixes=('','_profit'))
        quality['np_zero']=quality.netProfit_numeric.eq(0)
        quality['np_negative']=quality.netProfit_numeric.lt(0)
        quality['np_near_zero_diagnostic']=quality.netProfit_numeric.abs().le(10000)&quality.netProfit_numeric.ne(0)
        quality['np_reference_missing']=quality.netProfit_numeric.isna()
        quality['CFOToNP_candidate_valid']=quality.CFOToNP_numeric.notna()&quality.netProfit_numeric.gt(0)&~quality.np_near_zero_diagnostic
        quality['threshold_note']='abs(netProfit)<=10000 CNY is a diagnostic flag only; no raw deletion or winsorization'
        save(quality,'cash_flow_quality_flags.csv')
    cal=pd.read_csv(BASE/'trading_status/calendar.csv',dtype=str)
    days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day.eq('1'),'calendar_date']))
    months=pd.Series(days[days>='2015-01-01'],index=days[days>='2015-01-01']).resample('ME').last().dropna()
    membership=pd.read_csv(BASE/'constituents/historical_constituents.csv',dtype=str).fillna('')
    execution_calendar=days
    existing_index=pd.read_csv(BASE.parent/'code/data/csi300_daily.csv',usecols=['date'])
    execution_calendar=execution_calendar.union(pd.DatetimeIndex(pd.to_datetime(existing_index.date))).sort_values()
    panel=[]
    pb=normalized['pb']
    pb_months=pb[pb.date.isin(months.to_numpy())] if not pb.empty else pb
    pb_lookup={key:part.iloc[-1] for key,part in pb_months.groupby(['canonical_code','date'])} if not pb_months.empty else {}
    by_code={kind:{code:part for code,part in frame.groupby('canonical_code')} for kind,frame in normalized.items() if kind in METRICS and not frame.empty}
    for signal in months:
        date=str(signal.date())
        active=membership[membership.start_date.le(date)&(membership.end_date.eq('')|membership.end_date.gt(date))]
        members=set(active.ts_code)
        for code in codes:
            next_dates=execution_calendar[execution_calendar>signal]
            record=dict(code=code,signal_date=date,is_member=code in members,
                next_execution_date='' if not len(next_dates) else str(next_dates[0].date()),
                execution_within_research_period=bool(len(next_dates) and next_dates[0]<=pd.Timestamp('2025-12-31')))
            quote=pb_lookup.get((code,signal))
            record.update(pbMRQ=np.nan if quote is None else quote.pb_value,
                BP_candidate=np.nan if quote is None else quote.BP_candidate,
                BP_observation_date='' if quote is None else date,BP_report_date='',BP_pubDate='',
                BP_strict_pit_value=np.nan,BP_pit_status='daily_valuation_version_unverified')
            for kind,metrics in METRICS.items():
                frame=by_code.get(kind,{}).get(code,pd.DataFrame())
                eligible=frame[frame.disclosure_date.lt(signal)&frame.report_date.le(signal)&~frame.request_report_period_mismatch&~frame.disclosure_before_report] if not frame.empty else pd.DataFrame()
                eligible=eligible.sort_values(['report_date','disclosure_date','retrieved_at']) if not eligible.empty else eligible
                for metric in metrics:
                    available=eligible[eligible[metric+'_numeric'].notna()] if not eligible.empty else eligible
                    latest=None if available.empty else available.iloc[-1]
                    record[metric+'_candidate']=np.nan if latest is None else latest[metric+'_numeric']
                    record[metric+'_statDate']='' if latest is None else str(latest.report_date.date())
                    record[metric+'_pubDate']='' if latest is None else str(latest.disclosure_date.date())
                    record[metric+'_days_since_publication']=np.nan if latest is None else (signal-latest.disclosure_date).days
                    record[metric+'_report_age_days']=np.nan if latest is None else (signal-latest.report_date).days
                    record[metric+'_disclosure_lag_days']=np.nan if latest is None else (latest.disclosure_date-latest.report_date).days
                    record[metric+'_strict_pit_value']=np.nan
                    record[metric+'_source_api_code']='' if latest is None else latest.request_api_code
                    record[metric+'_pit_status']='no_eligible_record' if latest is None else 'disclosure_date_eligible_revision_history_unverified'
            reference=by_code.get('profit',{}).get(code,pd.DataFrame())
            cash_period=record.get('CFOToNP_statDate','')
            sign_reference=reference[reference.report_date.eq(pd.Timestamp(cash_period))&reference.disclosure_date.lt(signal)] if cash_period and not reference.empty else pd.DataFrame()
            np_value=np.nan if sign_reference.empty else sign_reference.sort_values('disclosure_date').iloc[-1].netProfit_numeric
            record['cash_netProfit_reference_candidate']=np_value
            record['CFOToNP_denominator_zero']=bool(pd.notna(np_value) and np_value==0)
            record['CFOToNP_denominator_negative']=bool(pd.notna(np_value) and np_value<0)
            record['CFOToNP_denominator_near_zero']=bool(pd.notna(np_value) and 0<abs(np_value)<=10000)
            record['CFOToNP_ratio_valid_candidate']=bool(pd.notna(np_value) and np_value>10000 and pd.notna(record.get('CFOToNP_candidate',np.nan)))
            panel.append(record)
    panel=pd.DataFrame(panel)
    panel.to_parquet(OUT/'monthly_all_658_candidates.parquet',index=False)
    constituents=panel[panel.is_member].copy()
    assert len(constituents)==39600 and len(months)==132
    for col in [c for c in panel if c.endswith('_pubDate') and c!='BP_pubDate']:
        used=pd.to_datetime(panel[col],errors='coerce');assert (used.isna()|used.lt(pd.to_datetime(panel.signal_date))).all()
    save(constituents,'monthly_constituent_candidates.csv')
    save(constituents.groupby('signal_date')[[c for c in constituents if c.endswith('_candidate')]].count().reset_index(),'monthly_candidate_coverage.csv')
    pb_coverage=[];pb_missing_dates=[]
    pb_indices=pb.groupby('canonical_code').indices if not pb.empty else {}
    for code in codes:
        observed=pb.iloc[pb_indices[code]] if code in pb_indices else pb.iloc[:0]
        prices=pd.read_parquet(BASE/'merged/individual_stocks'/f'{code}.parquet',columns=['date'])
        expected_dates=pd.DatetimeIndex(pd.to_datetime(prices.date)).unique()
        expected_dates=expected_dates[(expected_dates>='2015-01-01')&(expected_dates<='2025-12-31')]
        actual_dates=pd.DatetimeIndex(observed.date) if not observed.empty else pd.DatetimeIndex([])
        missing=expected_dates.difference(actual_dates)
        pb_missing_dates.extend(dict(code=code,date=str(date.date()),reason='existing_price_row_has_no_PB_API_row') for date in missing)
        for year in range(2012,2026):
            part=observed[observed.date.dt.year.eq(year)] if not observed.empty else observed
            expected_year=expected_dates[expected_dates.year==year]
            pb_coverage.append(dict(code=code,year=year,records=len(part),
                pb_nonmissing=0 if part.empty else int(part.pb_value.notna().sum()),
                pb_positive=0 if part.empty else int(part.pb_value.gt(0).sum()),
                pb_nonpositive=0 if part.empty else int(part.pb_nonpositive.sum()),
                existing_price_rows_in_research_period=len(expected_year),
                missing_PB_rows_vs_existing_prices=len(expected_year.difference(actual_dates)),
                baseline='Existing price dates during 2015-2025 only; not a claim of full historical trading coverage'))
    save(pd.DataFrame(pb_coverage),'pb_coverage_stock_year.csv')
    save(pd.DataFrame(pb_missing_dates,columns=['code','date','reason']),'pb_missing_dates_vs_existing_prices.csv')
    dupont=normalized.get('dupont',pd.DataFrame())
    if not dupont.empty:
        cross=dupont.merge(profit[['canonical_code','statDate','pubDate','roeAvg_numeric']],
            on=['canonical_code','statDate'],how='left',suffixes=('_dupont','_profit'))
        cross['ROE_difference']=cross.dupontROE_numeric-cross.roeAvg_numeric
        cross['comparison_note']='Current API ratios cross-check only; does not establish historical financial versions'
        save(cross,'roe_dupont_crosscheck.csv')
    definition=[
        ['pbMRQ','BaoStock历史日频市净率原值','元股价/每股净资产，历史财务版本未知'],
        ['BP_candidate','1/pbMRQ，仅PB>0时形成候选值','尚未证明历史估值分母的版本可追溯'],
        ['roeAvg','API平均净资产收益率原值','保留API比例数值，未去极值或标准化'],
        ['netProfit','API净利润，元','年内累计口径须以样本核验；不能直接当作单季度利润'],
        ['CFOToNP/CFOToOR/CFOToGr','API经营现金流与净利润/营业收入/营业总收入比率','累计现金流与累计分母形成比率，不能直接对比率差分构造单季度或TTM'],
        ['YOYPNI/YOYNI/YOYEPSBasic/YOYEquity','API同比增长字段','原始数值，优先YOYPNI；未合并为因子'],
        ['pubDate','API标记的财报披露日期','不等于已证明首次披露日，也不证明值为首次版本'],
        ['statDate','报告期截止日期','不能代替披露日期'],
        ['*_candidate','按pubDate<月末且报告期不晚于信号日筛选的最近有效报告值','仅日期可用候选，不可自动称为严格PIT'],
        ['*_strict_pit_value','严格历史版本验证后的研究值','本次未逐条确认历史版本，保留为空'],
        ['cash near-zero flag','abs(netProfit)<=10000元的诊断标记','阈值为本次诊断假设，不删除原始数据'],
        ['raw_api.sqlite','逐请求字段、字符串值、请求代码、季度、时间、空响应及失败','断点缓存与原始响应证据；成功空响应不反复下载']]
    save(pd.DataFrame(definition,columns=['field','definition','restriction']),'data_dictionary.csv')
    protected=json.loads((OUT/'protected_prices.json').read_text(encoding='utf-8'))
    def digest(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    assert all(digest(BASE/name)==value for name,value in protected.items())
    summary=dict(securities=len(codes),requested_years=[2012,2025],monthly_signals=len(months),monthly_member_rows=len(constituents),
        expected_logical_quarters=len(coverage),failed_requests=int(requests.status.eq('error').sum()),not_queried_quarters=int(coverage.status.eq('not_queried').sum()),
        raw_records={k:len(v) for k,v in normalized.items()},quarter_coverage=coverage.groupby('dataset').records.agg(['count','sum']).to_dict(),
        pb_missing_rows_vs_existing_prices=len(pb_missing_dates),
        pb_nonpositive_rows=0 if pb.empty else int(pb.pb_nonpositive.sum()),
        pb_missing_value_rows=0 if pb.empty else int(pb.pb_missing.sum()),
        strict_pit_status='UNVERIFIED: pubDate filtering does not certify original historical financial versions',
        same_day_disclosure_rule='pubDate strictly earlier than month-end signal; same-day disclosure first eligible on a later trading day',
        cash_basis='retain supplier ratios; no single-quarter or TTM construction performed',protected_price_files=len(protected),protected_unchanged=True)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()

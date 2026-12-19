"""Local acceptance after the one network scheduler has finished. Sends no requests."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,time,socket,sqlite3
sys.dont_write_bytecode=True
def deny(*a,**k):raise RuntimeError('Acceptance is local only; no network allowed')
socket.socket.connect=deny;socket.socket.connect_ex=deny;socket.create_connection=deny
import pandas as pd
import numpy as np
BASE=Path(__file__).resolve().parent;FIN=BASE/'financial_data';RUN=FIN/'unified_download';RESULT=RUN/'results'

def main():
    while True:
        state=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
        if state['phase'] in ['access_blocked_no_retry','transport_stopped','stopped_with_progress_saved']:
            print('Scheduler stopped; no automatic network retry; acceptance deferred',flush=True);return
        if state['phase'] in ['finished','finished_with_recorded_gaps']:break
        time.sleep(30)
    frames={k:pd.read_csv(RESULT/(k+'_raw.csv'),dtype=str,keep_default_na=False) for k in ['pb','profit','cash_flow','growth']}
    monthly=pd.read_parquet(RESULT/'monthly_120_member_candidates.parquet')
    assert len(monthly)==36000 and monthly.signal_date.nunique()==120
    issues=[];field_stats=[]
    requested={'pb':['pbMRQ'],'profit':['roeAvg','netProfit'],'cash_flow':['CFOToNP','CFOToOR','CFOToGr'],'growth':['YOYPNI','YOYNI','YOYEPSBasic','YOYEquity']}
    for kind,fields in requested.items():
        f=frames[kind];date_col='date' if kind=='pb' else 'statDate'
        f['_date']=pd.to_datetime(f[date_col],errors='coerce');f['_year']=f._date.dt.year
        f['_quarter']=f._date.dt.quarter
        if kind!='pb':
            f['_pub']=pd.to_datetime(f.pubDate,errors='coerce')
            bad=f._date.isna()|f._pub.isna()|f._pub.lt(f._date)
            for row in f.loc[bad].to_dict('records'):issues.append(dict(dataset=kind,code=row['canonical_code'],date=row[date_col],field='pubDate/statDate',reason='invalid_date_order'))
        for field in fields:
            values=pd.to_numeric(f[field],errors='coerce')
            bad=values.isna()|~np.isfinite(values)
            for year,q in f[['_year','_quarter']].drop_duplicates().itertuples(index=False,name=None):
                mask=f._year.eq(year)&f._quarter.eq(q)
                field_stats.append(dict(dataset=kind,field=field,year=year,quarter=q,records=int(mask.sum()),nonmissing=int((mask&~bad).sum()),
                    zero=int((mask&values.eq(0)).sum()),negative=int((mask&values.lt(0)).sum())))
            for i in f.index[bad]:issues.append(dict(dataset=kind,code=f.loc[i,'canonical_code'],date=f.loc[i,date_col],field=field,reason='raw_missing_or_nonfinite'))
    # Preserve duplicate alias rows; audit conflicting values rather than silently choosing a correction.
    duplicate=[]
    for k in ['profit','cash_flow','growth']:
        f=frames[k];dups=f[f.duplicated(['canonical_code','statDate'],keep=False)]
        for (code,stat),g in dups.groupby(['canonical_code','statDate']):
            duplicate.append(dict(dataset=k,code=code,statDate=stat,rows=len(g),
                target_values_conflict=any(g[col].nunique()>1 for col in requested[k]),action='all raw versions/aliases retained'))
    cf=frames['cash_flow'].copy();profit=frames['profit'].copy()
    profit=profit.sort_values(['pubDate','retrieved_at']).drop_duplicates(['canonical_code','statDate'],keep='last')
    cash=cf.merge(profit[['canonical_code','statDate','pubDate','netProfit']],on=['canonical_code','statDate'],how='left',suffixes=('','_profit'))
    npvalue=pd.to_numeric(cash.netProfit,errors='coerce');ratio=pd.to_numeric(cash.CFOToNP,errors='coerce')
    cash['denominator_zero']=npvalue.eq(0);cash['denominator_negative']=npvalue.lt(0)
    cash['denominator_missing']=npvalue.isna();cash['near_zero_diagnostic_abs_CNY_10000']=npvalue.abs().le(10000)
    cash['CFOToNP_positive_denominator_candidate']=ratio.notna()&npvalue.gt(10000)
    cash['basis']='Cumulative/YTD; ratios not standalone-quarter or TTM; no absolute CFO reconstruction'
    cash.to_csv(RESULT/'cash_flow_quality_flags.csv',index=False,encoding='utf-8-sig')

    profit_groups={c:g for c,g in frames['profit'].groupby('canonical_code')}
    denom=[];latest_cash_dates=[]
    cash_groups={c:g for c,g in frames['cash_flow'].groupby('canonical_code')}
    for r in monthly.itertuples():
        p=profit_groups.get(r.code,pd.DataFrame());period=r.CFOToNP_statDate;signal=r.signal_date
        eligible=p[p.statDate.eq(period)&p.pubDate.lt(signal)] if not p.empty and period else pd.DataFrame()
        denom.append(np.nan if eligible.empty else pd.to_numeric(eligible.sort_values('pubDate').iloc[-1].netProfit,errors='coerce'))
        c=cash_groups.get(r.code,pd.DataFrame());eligible_c=c[c.pubDate.lt(signal)&c.statDate.le(signal)] if not c.empty else pd.DataFrame()
        latest_cash_dates.append('' if eligible_c.empty else eligible_c.sort_values(['statDate','pubDate']).iloc[-1].statDate)
    monthly['cash_denominator_same_report_candidate']=denom
    monthly['cash_latest_public_report_date']=latest_cash_dates
    monthly['CFOToNP_matches_latest_public_report']=monthly.CFOToNP_statDate.eq(monthly.cash_latest_public_report_date)&monthly.CFOToNP_statDate.ne('')
    monthly['CFOToNP_valid_positive_denominator_candidate']=pd.Series(denom).gt(10000)&monthly.CFOToNP_candidate.notna()
    monthly['cash_near_zero_diagnostic']=pd.Series(denom).abs().le(10000)
    for col in [c for c in monthly if c.endswith('_pubDate')]:
        pub=pd.to_datetime(monthly[col],errors='coerce');assert (pub.isna()|pub.lt(pd.to_datetime(monthly.signal_date))).all()
    monthly.to_parquet(RESULT/'monthly_120_member_candidates.parquet',index=False)
    monthly.to_csv(RESULT/'monthly_120_member_candidates.csv',index=False,encoding='utf-8-sig')
    # Publication-date sample checks use only already saved issuer announcements.
    originals=pd.read_csv(FIN/'pit_announcement_samples.csv',dtype=str)
    refs={'600519':49523329882.40,'000001':28928000000.0,'600518':4094646237.18,'002450':2475839648.00,'302132':113451526.96}
    pit=[]
    for v in originals.itertuples():
        code=v.code+('.SH' if v.code.startswith('6') else '.SZ');p=profit_groups.get(code,pd.DataFrame())
        matches=p[p.statDate.eq(v.statDate)] if not p.empty else pd.DataFrame()
        for r in matches.itertuples():
            val=pd.to_numeric(r.netProfit,errors='coerce')
            pit.append(dict(code=code,statDate=v.statDate,api_pubDate=r.pubDate,saved_announcement_date=v.official_pubDate,
                publication_matches=r.pubDate==v.official_pubDate,api_netProfit=val,saved_original_netProfit=refs[v.code],
                original_NP_matches=bool(pd.notna(val) and abs(val-refs[v.code])<=1),source=v.url,
                conclusion='Sample only; all historical first-disclosure versions remain uncertified'))
    pd.DataFrame(pit).to_csv(RESULT/'PIT_saved_announcement_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(issues).to_csv(RESULT/'raw_field_anomalies.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(field_stats).to_csv(RESULT/'field_completeness_year_quarter.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(duplicate).to_csv(RESULT/'duplicate_alias_audit.csv',index=False,encoding='utf-8-sig')
    monthly.groupby(['signal_date','PB_category']).size().unstack(fill_value=0).to_csv(RESULT/'PB_monthly_status_counts.csv',encoding='utf-8-sig')
    definitions=[['pbMRQ','BaoStock original daily MRQ price-to-book ratio; no teacher PB substitution','nonpositive/missing preserved; historical denominator vintage uncertified'],
        ['roeAvg','Supplier average ROE; parent-profit/mean-parent-equity supported by saved sample','not automatically equal issuer weighted-average ROE; cumulative period'],
        ['netProfit','Supplier consolidated cumulative net profit, CNY','not automatically parent net profit or standalone-quarter amount'],
        ['CFOToNP','Cumulative operating cash flow / same-period net profit','zero, negative or near-zero denominator flagged; no ratio differencing'],
        ['CFOToOR/CFOToGr','Cumulative cash-flow ratios relative to operating/total revenue','kept separately; not transformed into a combined factor'],
        ['YOYPNI','Supplier same-period parent net-profit growth candidate','YTD comparison; negative-base formula and historical revisions not fully independently certified'],
        ['YOYNI/YOYEPSBasic/YOYEquity','Other supplier growth fields retained as returned','not merged or substituted'],
        ['pubDate/statDate','Disclosure date / report-period end','pubDate strictly before signal; no first-vintage certification'],
        ['*_candidate','Publication-date-eligible raw candidate','older-report carries and denominator issues flagged; no IC, returns or modeling'],
        ['wire_calls','Persistent count of socket sends/reservations, across all endpoints and pages','China calendar date, <=45000 per project; other users on same public IP not observable']]
    pd.DataFrame(definitions,columns=['field','definition','restriction']).to_csv(RESULT/'data_dictionary.csv',index=False,encoding='utf-8-sig')
    summary=json.loads((RESULT/'summary.json').read_text(encoding='utf-8'))
    with sqlite3.connect(RUN/'download.sqlite') as d:
        counts=dict(d.execute('select china_date,count(*) from wire_calls group by china_date'))
        assert all(v<=45000 for v in counts.values())
        requests=pd.read_sql_query('select * from tasks',d)
        requests[requests.status.isin(['error','source_gap','empty'])].to_csv(RESULT/'empty_failed_and_source_gaps.csv',index=False,encoding='utf-8-sig')
    summary.update(local_quality_acceptance_complete=True,strict_PIT_certified=False,saved_issuer_samples_checked=len(pit),
        cash_denominator_flags_preserved=True,raw_values_imputed=False,monthly_records=36000,daily_wire_calls_verified=counts)
    (RESULT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    state.update(phase='accepted_with_source_gaps' if requests.status.isin(['error','source_gap']).any() else 'accepted',
        quality_acceptance_time=datetime.now(timezone.utc).isoformat(),summary=summary)
    (RUN/'status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__':main()

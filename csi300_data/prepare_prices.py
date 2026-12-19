"""Audit and supplement raw prices without editing course inputs or running factors."""
from pathlib import Path
import sys, json, hashlib, io, tarfile, socket, time
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'code/data'
sys.path.insert(0,str(HERE/'.packages'))
import baostock as bs
from collect_membership import query,write

FIELDS=['open','close','high','low','preclose','volume','amount','turnover_rate','adj_factor','pct_change','tradestatus','is_st']
WIDE={'open':'open','close':'close','high':'high','low':'low','vol':'volume','amount':'amount','turnover_rate':'turnover_rate','adj_factor':'adj_factor','is_st':'is_st'}
RAW={'turn':'turnover_rate','pctChg':'pct_change','isST':'is_st','backAdjustFactor':'adj_factor'}
TAR=ROOT/'旧成果归档_2026-12-09/final_project/market_holdout/a-share-raw-v0.tar'

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def numeric(frame):
    frame=frame.rename(columns=RAW).copy()
    frame.index=pd.DatetimeIndex(pd.to_datetime(frame.index),name='date')
    for field in FIELDS:
        frame[field]=pd.to_numeric(frame[field],errors='coerce') if field in frame else np.nan
    return frame[FIELDS].replace([np.inf,-np.inf],np.nan)

def join_missing(target, supplement, label, provenance):
    supplement=supplement.reindex(target.index)
    for field in FIELDS:
        good=supplement[field].notna()
        if field in ['open','close','high','low','preclose','adj_factor']:good &= supplement[field].gt(0)
        if field in ['volume','amount','turnover_rate']:good &= supplement[field].ge(0)
        mask=target[field].isna()&good
        target.loc[mask,field]=supplement.loc[mask,field]
        provenance.loc[mask,field]=label
    return target

def segments(mask,calendar):
    changes=np.diff(np.r_[False,mask,False].astype(int))
    return [(calendar[a],calendar[b-1]) for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))]

def main():
    for name in ['audit','logs','index','merged/individual_stocks','daily_prices/individual_stocks','trading_status']:
        (HERE/name).mkdir(parents=True,exist_ok=True)
    inputs=sorted([p for p in (ROOT/'code').rglob('*') if p.is_file()]+[p for p in ROOT.iterdir() if p.is_file()])
    before={str(p.relative_to(ROOT)):digest(p) for p in inputs}
    membership=pd.read_csv(HERE/'constituents/historical_constituents.csv',dtype=str).fillna('')
    master=pd.read_csv(HERE/'trading_status/security_master.csv',dtype=str).fillna('').set_index('code')
    cal=pd.read_csv(HERE/'trading_status/calendar.csv',dtype=str)
    calendar=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day.eq('1'),'calendar_date']))
    calendar=calendar[(calendar>='2013-07-01')&(calendar<='2025-12-31')]
    snapshots=pd.read_csv(HERE/'audit/membership_crosscheck.csv')
    monthly_days=pd.DatetimeIndex(pd.read_csv(HERE/'audit/daily_membership_counts.csv').date).to_series().resample('ME').last().dropna()

    overview=[]; missing=[]; field_audit=[]; comparisons=[]; requests_log=[]; factors_log=[]; windows=[]
    socket.setdefaulttimeout(20)
    login=bs.login()
    online=login.error_code=='0'
    course={name:pd.read_csv(DATA/f'{name}_sh.csv',index_col=0,parse_dates=True) for name in WIDE}
    t=tarfile.open(TAR)
    members={m.name:m for m in t.getmembers()}
    codes=sorted(membership.ts_code.unique())
    index=pd.read_csv(DATA/'csi300_daily.csv',parse_dates=['date'])
    write(index[index.date.between('2015-01-01','2025-12-31')],HERE/'index/csi300_index.csv')
    for number,code in enumerate(codes,1):
        symbol=('sh.' if code.endswith('.SH') else 'sz.')+code[:6]
        target_path=HERE/'merged/individual_stocks'/f'{code}.parquet'
        frame=pd.DataFrame(np.nan,index=calendar,columns=FIELDS)
        provenance=pd.DataFrame('',index=calendar,columns=FIELDS)
        # Preserve the teacher's existing wide table values with explicit unit conversion.
        teacher_present=code in course['close']
        if teacher_present:
            for name,field in WIDE.items():
                frame[field]=course[name][code].reindex(calendar)
                provenance.loc[frame[field].notna(),field]='teacher_wide'
            frame['volume']*=100
            frame['amount']*=1000
        direct=DATA/f'{symbol}.csv'
        if direct.exists():
            teacher_present=True
            x=numeric(pd.read_csv(direct,index_col='date',parse_dates=True))
            join_missing(frame,x,'teacher_individual',provenance)
        rawpath=DATA/'raw/sse_daily'/f'{symbol}.csv'
        if rawpath.exists():
            join_missing(frame,numeric(pd.read_csv(rawpath,index_col='date',parse_dates=True)),'teacher_raw',provenance)
        if symbol in master.index:
            metadata=master.loc[symbol]
            ipo=metadata.ipoDate
            end=metadata.outDate
            name=metadata.code_name
        else:ipo='';end='';name=membership.loc[membership.ts_code.eq(code),'name'].iloc[0]
        active=np.ones(len(calendar),dtype=bool)
        if ipo:active &= calendar>=pd.Timestamp(ipo)
        if end:active &= calendar<pd.Timestamp(end)
        research=active&(calendar>='2015-01-01')
        baseline=frame.copy()
        filename=f'raw/bars_daily/CN_{"SSE" if code.endswith(".SH") else "SZSE"}_{code[:6]}.parquet'
        factorfile=filename.replace('bars_daily','adj_factors')
        supplement=None
        if filename in members:
            raw=pd.read_parquet(io.BytesIO(t.extractfile(members[filename]).read()))
            assert not raw.date.duplicated().any(),f'duplicate archive dates {code}'
            if 'adjustflag' in raw:assert raw.adjustflag.astype(str).eq('3').all(),f'adjusted prices {code}'
            supplement=numeric(raw.set_index('date'))
            if factorfile in members:
                factor=pd.read_parquet(io.BytesIO(t.extractfile(members[factorfile]).read()))
                factor['dividOperateDate']=pd.to_datetime(factor.dividOperateDate)
                assert not factor.dividOperateDate.duplicated().any()
                series=pd.to_numeric(factor.set_index('dividOperateDate').backAdjustFactor,errors='coerce').sort_index()
                supplement['adj_factor']=series.reindex(series.index.union(supplement.index)).sort_index().ffill().reindex(supplement.index)
                # No backward fill before the earliest documented corporate action.
            if code=='302132.SZ':
                alias=pd.read_parquet(io.BytesIO(t.extractfile(members['raw/adj_factors/CN_SZSE_300114.parquet']).read()))
                old=pd.to_numeric(alias.set_index(pd.to_datetime(alias.dividOperateDate)).backAdjustFactor,errors='coerce').sort_index()
                old=old.reindex(old.index.union(supplement.index)).sort_index().ffill().reindex(supplement.index)
                # The issuer confirms a code-only change with unchanged holdings.
                # BaoStock resets this factor to 1 for one day on 2025-02-17.
                before_change=supplement.index<=pd.Timestamp('2025-02-17')
                supplement.loc[before_change,'adj_factor']=old.loc[before_change]
            aligned=supplement.reindex(calendar)
            for field in ['open','close','high','low','volume','amount','turnover_rate']:
                paired=frame[field].notna()&aligned[field].notna()
                if paired.any():
                    left=frame.loc[paired,field];right=aligned.loc[paired,field]
                    relative=(left-right).abs()/right.abs().clip(lower=1e-10)
                    comparisons.append(dict(code=code,field=field,overlap=int(paired.sum()),
                        mismatched=int((~np.isclose(left,right,rtol=2e-5,atol=1e-4)).sum()),max_relative=float(relative.max())))
            paired=frame.adj_factor.gt(0)&aligned.adj_factor.gt(0)
            if paired.any():
                ratios=frame.loc[paired,'adj_factor']/aligned.loc[paired,'adj_factor']
                scale=float(ratios.median());deviation=float((ratios/scale-1).abs().max())
                factors_log.append(dict(code=code,scale=scale,max_ratio_deviation=deviation,overlap=int(paired.sum())))
                # Use the provider's independent full-precision backward factor as


            exact= supplement['adj_factor'].reindex(calendar)
            frame['adj_factor']=exact
            provenance['adj_factor']=''
            provenance.loc[exact.notna(),'adj_factor']='archived_baostock_raw_v0'
            frame['turnover_rate']=supplement.turnover_rate.reindex(calendar)
            provenance['turnover_rate']=''
            provenance.loc[frame.turnover_rate.notna(),'turnover_rate']='archived_baostock_raw_v0'
            join_missing(frame,supplement,'archived_baostock_raw_v0',provenance)
        # A previous download is a reusable source, with per-field provenance intact.
        if target_path.exists():
            previous=pd.read_parquet(target_path).rename(columns={'index':'date','calendar_date':'date'}).set_index('date')
            join_missing(frame,numeric(previous),'previous_completed_download',provenance)
        # Only unresolved dates are requested. Suspensions need a status record, not fabricated trades.
        needed=active&frame.tradestatus.ne(0).to_numpy()&(frame[['open','close','high','low','preclose','volume','amount','turnover_rate','pct_change','tradestatus']].isna().any(axis=1).to_numpy())
        for first,last in segments(needed,calendar):
            request_path=HERE/'daily_prices/individual_stocks'/f'{code}_{first:%Y%m%d}_{last:%Y%m%d}.csv'
            try:
                if request_path.exists():downloaded=pd.read_csv(request_path,index_col='date',parse_dates=True)
                elif online:
                    downloaded=query(bs.query_history_k_data_plus(symbol,'date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST',start_date=str(first.date()),end_date=str(last.date()),adjustflag='3'))
                    write(downloaded,request_path)
                    downloaded=downloaded.set_index('date')
                    time.sleep(.2)
                else:raise RuntimeError('BaoStock login unavailable')
                join_missing(frame,numeric(downloaded),'baostock_new_raw',provenance)
                requests_log.append(dict(code=code,start=str(first.date()),end=str(last.date()),ok=True,rows=len(downloaded),error=''))
            except Exception as exc:
                requests_log.append(dict(code=code,start=str(first.date()),end=str(last.date()),ok=False,rows=0,error=str(exc)))
        if (active&frame.adj_factor.isna().to_numpy()).any() and online:
            factor_path=HERE/'daily_prices/individual_stocks'/f'{code}_adjustment_events.csv'
            try:
                if factor_path.exists():events=pd.read_csv(factor_path)
                else:
                    events=query(bs.query_adjust_factor(code=symbol,start_date='1990-01-01',end_date='2025-12-31'))
                    write(events,factor_path);time.sleep(.2)
                if len(events):
                    series=pd.to_numeric(events.set_index(pd.to_datetime(events.dividOperateDate)).backAdjustFactor,errors='coerce').sort_index()
                    f=series.reindex(series.index.union(calendar)).sort_index().ffill().reindex(calendar)
                    frame['adj_factor']=f
                    provenance['adj_factor']=''
                    provenance.loc[f.notna(),'adj_factor']='baostock_new_factor'
            except Exception as exc:
                requests_log.append(dict(code=code,start='1990-01-01',end='2025-12-31',ok=False,rows=0,error='factor '+str(exc)))
        member=np.zeros(len(calendar),dtype=bool)
        for row in membership[membership.ts_code.eq(code)].itertuples():
            member |= (calendar>=pd.Timestamp(row.start_date))&((calendar<pd.Timestamp(row.end_date)) if row.end_date else True)
        # Keep observed data within listing bounds. Do not turn missing prices into zeros.
        frame=frame.loc[active].copy();provenance=provenance.loc[active].copy()
        frame.index.name='date'
        expected=research[active]
        in_index=member[active]&(frame.index>='2015-01-01')
        required=FIELDS[:10]
        field_missing=frame[required].isna()
        for field in required:
            field_audit.append(dict(code=code,field=field,expected_days=int(expected.sum()),
                missing_before=int(baseline.loc[calendar[research],field].isna().sum()),
                missing_after=int(field_missing.loc[expected,field].sum()),member_missing=int(field_missing.loc[in_index,field].sum())))
        gap=expected&field_missing.any(axis=1)
        for day in frame.index[gap]:
            missing.append(dict(code=code,date=str(day.date()),member=bool(member[calendar.get_loc(day)]),
                fields='|'.join(field_missing.columns[field_missing.loc[day]]),tradestatus=frame.loc[day,'tradestatus']))
        valid=frame.close.gt(0)&frame.adj_factor.gt(0)&frame.tradestatus.eq(1)
        for day in monthly_days:
            if day in frame.index and member[calendar.get_loc(day)]:
                prior=valid.loc[:day]
                windows.append(dict(code=code,signal_date=str(day.date()),valid_observations=int(prior.sum()),
                    window20=int(prior.tail(20).sum())==20,window60=int(prior.tail(60).sum())==60,
                    window120=int(prior.tail(120).sum())==120,window252=int(prior.tail(252).sum())==252))
        invalid=((frame[['open','close','high','low','adj_factor']]<=0).any(axis=1)|
                 (frame[['volume','amount','turnover_rate']]<0).any(axis=1))
        price_error=(frame.high<frame.low)|(frame.open>frame.high)|(frame.open<frame.low)|(frame.close>frame.high)|(frame.close<frame.low)
        overview.append(dict(code=code,name=name,exchange=code[-2:],ipo_date=ipo,delist_date=end,
            teacher_covered=teacher_present,teacher_price_rows=int(baseline.loc[calendar[research],'close'].notna().sum()),
            expected_days=int(expected.sum()),price_missing_before=int(baseline.loc[calendar[research],'close'].isna().sum()),
            price_missing_after=int(frame.loc[expected,'close'].isna().sum()),any_field_missing_after=int(gap.sum()),
            known_suspended_days=int(frame.loc[expected,'tradestatus'].eq(0).sum()),member_expected_days=int(in_index.sum()),
            member_any_field_missing=int(field_missing.loc[in_index].any(axis=1).sum()),invalid_value_days=int((invalid&expected).sum()),
            price_logic_error_days=int((price_error&expected).sum()),factor_decrease_days=int((frame.adj_factor.diff()< -1e-8).sum()),
            archive_filled_cells=int(provenance.eq('archived_baostock_raw_v0').sum().sum()),
            new_download_filled_cells=int(provenance.isin(['baostock_new_raw','baostock_new_factor']).sum().sum())))
        output=frame.assign(code=code,name=name,is_member=member[active])
        output['teacher_adj_factor']=baseline.adj_factor.reindex(output.index)
        output['teacher_turnover_rate']=baseline.turnover_rate.reindex(output.index)
        output['historical_code']=code
        if code=='302132.SZ':
            output.loc[output.index<'2025-02-17','historical_code']='300114.SZ'
        for field in FIELDS:output[field+'_source']=provenance[field]
        output['upper_limit']=np.nan;output['lower_limit']=np.nan
        temp=target_path.with_suffix('.tmp');output.reset_index().to_parquet(temp,index=False);temp.replace(target_path)
        if number%20==0 or number==len(codes):
            print(f'Prices {number}/{len(codes)}; request failures {sum(not r["ok"] for r in requests_log)}',flush=True)
            write(pd.DataFrame(overview),HERE/'audit/stock_coverage.csv')
            write(pd.DataFrame(requests_log,columns=['code','start','end','ok','rows','error']),HERE/'logs/download_requests.csv')
    t.close()
    if online:bs.logout()
    for rows,name in [(overview,'stock_coverage'),(missing,'missing_dates'),(field_audit,'field_completeness'),
                      (comparisons,'source_reconciliation'),(factors_log,'factor_alignment'),(windows,'lookback_coverage')]:
        write(pd.DataFrame(rows),HERE/'audit'/f'{name}.csv')
    after={str(p.relative_to(ROOT)):digest(p) for p in inputs}
    assert before==after,'Original input changed'
    write(pd.DataFrame([dict(path=p,sha256=h,unchanged=h==after[p]) for p,h in before.items()]),HERE/'audit/original_fingerprints.csv')
    write(pd.DataFrame(requests_log,columns=['code','start','end','ok','rows','error']),HERE/'logs/download_requests.csv')
    write(pd.DataFrame([dict(canonical_code='302132.SZ',old_code='300114.SZ',change_date='2025-02-17',
        source_url='https://disc.static.szse.cn/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF',
        factor_rule='Use old-code factors through code-change day; new-code factor resumes the same level on 2025-02-18')]),HERE/'trading_status/security_aliases.csv')
    stats=pd.DataFrame(overview)
    summary=dict(interpreter=sys.executable,stocks=len(stats),teacher_covered=int(stats.teacher_covered.sum()),
        teacher_completely_absent=int((~stats.teacher_covered).sum()),
        teacher_missing_price_rows=int(stats.price_missing_before.sum()),final_missing_price_rows=int(stats.price_missing_after.sum()),
        final_any_field_missing_rows=int(stats.any_field_missing_after.sum()),member_missing_rows=int(stats.member_any_field_missing.sum()),
        known_suspended_days=int(stats.known_suspended_days.sum()),archive_filled_cells=int(stats.archive_filled_cells.sum()),
        new_download_filled_cells=int(stats.new_download_filled_cells.sum()),request_failures=sum(not r['ok'] for r in requests_log),
        invalid_values=int(stats.invalid_value_days.sum()),price_logic_errors=int(stats.price_logic_error_days.sum()),
        upper_lower_limits_available=False,warmup_start='2013-07-01',research_start='2015-01-01',original_files_verified=len(before))
    (HERE/'audit/coverage_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

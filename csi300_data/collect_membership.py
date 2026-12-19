"""Collect dated memberships and validate effective-date intervals. Run in Spyder."""
from pathlib import Path
import sys, socket, time, json, hashlib
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'.packages'))
import baostock as bs

def write(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    frame.to_csv(temp,index=False,encoding='utf-8-sig')
    temp.replace(path)

def query(result):
    if result.error_code!='0': raise RuntimeError(result.error_msg)
    rows=[]
    while result.next(): rows.append(result.get_row_data())
    if result.error_code!='0': raise RuntimeError(result.error_msg)
    return pd.DataFrame(rows,columns=result.fields)

def main():
    socket.setdefaulttimeout(20)
    source=HERE/'constituents/source'
    checks=[]
    intervals=pd.read_csv(source/'csi300_membership_intervals.csv',dtype=str).fillna('')
    intervals['code']=intervals.code.str.zfill(6)
    intervals['ts_code']=intervals.code+intervals.code.map(lambda c:'.SH' if c.startswith('6') else '.SZ')
    intervals['source']='frozen_public_reconstruction_c85b24f; BaoStock crosscheck'
    events=pd.read_csv(source/'csi300_adjustment_events.csv',dtype=str).fillna('')
    login=bs.login()
    if login.error_code!='0': raise RuntimeError(login.error_msg)
    try:
        cal_path=HERE/'trading_status/calendar.csv'
        if cal_path.exists(): cal=pd.read_csv(cal_path,dtype=str)
        else:
            cal=query(bs.query_trade_dates(start_date='2013-07-01',end_date='2025-12-31'))
            write(cal,cal_path)
        dates=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day.eq('1'),'calendar_date']))
        research=dates[dates>='2015-01-01']
        months=pd.Series(research,index=research).resample('ME').last().dropna()
        event_dates=events.loc[events.effective_date.between('2015-01-01','2025-12-31'),'effective_date'].unique()
        test_dates=set(months.dt.strftime('%Y-%m-%d'))|{'2015-01-05'}
        for day in event_dates:
            prior=research[research<pd.Timestamp(day)]
            after=research[research>=pd.Timestamp(day)]
            if len(prior):test_dates.add(str(prior[-1].date()))
            if len(after):test_dates.add(str(after[0].date()))
        for i,day in enumerate(sorted(test_dates),1):
            path=source/'baostock_snapshots'/f'{day}.csv'
            try:
                if path.exists(): frame=pd.read_csv(path,dtype=str)
                else:
                    frame=query(bs.query_hs300_stocks(date=day));time.sleep(.15)
                    if len(frame)!=300 or frame.code.nunique()!=300: raise ValueError(f'count={len(frame)}')
                    write(frame,path)
                actual=set(frame.code.str[3:])
                reconstructed=set(intervals.loc[intervals.start_date.le(day)&(intervals.end_date.eq('')|intervals.end_date.gt(day)),'code'])
                checks.append(dict(date=day,baostock_count=len(actual),reconstructed_count=len(reconstructed),
                    baostock_only='|'.join(sorted(actual-reconstructed)), reconstruction_only='|'.join(sorted(reconstructed-actual)),
                    matched=actual==reconstructed,error=''))
                if day in set(months.dt.strftime('%Y-%m-%d')):
                    frame=frame.assign(snapshot_date=day,source='BaoStock query_hs300_stocks(date)')
                    write(frame,HERE/'constituents/monthly_constituents'/f'{day[:7]}.csv')
            except Exception as exc:
                checks.append(dict(date=day,matched=False,error=str(exc)))
            write(pd.DataFrame(checks),HERE/'audit/membership_crosscheck.csv')
            if i%20==0: print(f'Membership {i}/{len(test_dates)}',flush=True)
        basic_path=HERE/'trading_status/security_master.csv'
        if not basic_path.exists():write(query(bs.query_stock_basic()),basic_path)
    finally:bs.logout()
    hist=intervals[intervals.start_date.le('2025-12-31')&(intervals.end_date.eq('')|intervals.end_date.gt('2015-01-01'))]
    write(hist,HERE/'constituents/historical_constituents.csv')
    write(events[events.effective_date.between('2015-01-01','2025-12-31')],HERE/'constituents/adjustment_events.csv')
    daily=[]
    for date in research:
        d=str(date.date())
        s=hist[hist.start_date.le(d)&(hist.end_date.eq('')|hist.end_date.gt(d))]
        daily.append(dict(date=d,count=len(s),unique=s.code.nunique()))
    write(pd.DataFrame(daily),HERE/'audit/daily_membership_counts.csv')
    summary=dict(intervals=len(hist),unique_stocks=hist.ts_code.nunique(),
        shanghai=hist.loc[hist.ts_code.str.endswith('.SH'),'ts_code'].nunique(),
        shenzhen=hist.loc[hist.ts_code.str.endswith('.SZ'),'ts_code'].nunique(),
        verified_snapshots=len(checks),mismatch_snapshots=sum(not x['matched'] for x in checks),
        monthly_files=len(list((HERE/'constituents/monthly_constituents').glob('*.csv'))),
        invalid_daily_counts=sum(x['count']!=300 or x['unique']!=300 for x in daily),
        publication_after_effective=int((events.publish_date.gt(events.effective_date)&events.effective_date.between('2015-01-01','2025-12-31')).sum()))
    (HERE/'audit/membership_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

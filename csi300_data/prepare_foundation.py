from pathlib import Path
import pandas as pd
import socket
import baostock as bs
from collect_membership import write,query

def main():
    here=Path(__file__).resolve().parent
    a=pd.read_csv(here/'constituents/source/csi300_membership_intervals.csv',dtype=str).fillna('')
    a['code']=a.code.str.zfill(6)
    a['ts_code']=a.code+a.code.map(lambda c:'.SH' if c.startswith('6') else '.SZ')
    a['source']='frozen_public_reconstruction_c85b24f; BaoStock crosscheck in progress'
    a=a[a.start_date.le('2025-12-31')&(a.end_date.eq('')|a.end_date.gt('2015-01-01'))]
    write(a,here/'constituents/historical_constituents.csv')
    calendar=pd.read_csv(here/'trading_status/calendar.csv',dtype=str)
    days=calendar.loc[calendar.is_trading_day.eq('1')&calendar.calendar_date.ge('2015-01-01'),'calendar_date']
    rows=[]
    for day in days:
        s=a[a.start_date.le(day)&(a.end_date.eq('')|a.end_date.gt(day))]
        rows.append(dict(date=day,count=len(s),unique=s.code.nunique()))
    write(pd.DataFrame(rows),here/'audit/daily_membership_counts.csv')
    socket.setdefaulttimeout(20)
    bs.login()
    try:write(query(bs.query_stock_basic()),here/'trading_status/security_master.csv')
    finally:bs.logout()
    print('Foundation prepared',len(a),a.ts_code.nunique(),flush=True)

if __name__=='__main__':main()

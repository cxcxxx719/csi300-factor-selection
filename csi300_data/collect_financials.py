"""Resumable financial collection in the existing Spyder/Anaconda environment."""
from pathlib import Path
import sys,json,time,socket,sqlite3,hashlib,argparse
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
OUT=BASE/'financial_data'
DB=OUT/'raw_api.sqlite'
SERVICE_BLOCK=OUT/'service_block.json'
APIS={'profit':'query_profit_data','cash_flow':'query_cash_flow_data','growth':'query_growth_data','dupont':'query_dupont_data'}
_CONNECTION=None

def connection():
    global _CONNECTION
    if _CONNECTION is None:
        _CONNECTION=sqlite3.connect(DB,timeout=60)
        _CONNECTION.execute('PRAGMA busy_timeout=60000')
    return _CONNECTION

def setup():
    OUT.mkdir(exist_ok=True)
    with connection() as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS responses (kind TEXT,canonical TEXT,api_code TEXT,year INTEGER,quarter INTEGER,fields_json TEXT,rows_json TEXT,fetched_at TEXT,status TEXT,error TEXT,PRIMARY KEY(kind,canonical,api_code,year,quarter))')
        db.execute('CREATE TABLE IF NOT EXISTS response_history (kind TEXT,canonical TEXT,api_code TEXT,year INTEGER,quarter INTEGER,fields_json TEXT,rows_json TEXT,fetched_at TEXT,status TEXT,error TEXT)')

def initialize():
    if SERVICE_BLOCK.exists():raise RuntimeError('BaoStock access blocked; resolve supplier access before resuming')
    import baostock as bs
    socket.setdefaulttimeout(15)
    r=bs.login()
    if r.error_code!='0':raise RuntimeError(r.error_msg)

def fetch(kind,canonical,api_code,year=0,quarter=0,start='',end=''):
    if SERVICE_BLOCK.exists():raise RuntimeError('BaoStock access blocked; no further API requests sent')
    import baostock as bs
    with connection() as db:
        previous=db.execute('SELECT status FROM responses WHERE kind=? AND canonical=? AND api_code=? AND year=? AND quarter=?',(kind,canonical,api_code,year,quarter)).fetchone()
    if previous and previous[0]=='ok':return 0,0
    fields=[];rows=[];error=''
    for attempt in range(3):
        began=time.monotonic()
        try:
            if kind=='pb':
                r=bs.query_history_k_data_plus(api_code,'date,code,pbMRQ',start_date=start,end_date=end,frequency='d',adjustflag='3')
            else:r=getattr(bs,APIS[kind])(code=api_code,year=year,quarter=quarter)
            if r.error_code!='0':raise RuntimeError(f'{r.error_code}: {r.error_msg}')
            fields=list(r.fields);rows=[]
            while r.next():rows.append(r.get_row_data())
            if r.error_code!='0':raise RuntimeError(f'{r.error_code}: {r.error_msg}')
            error='';break
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
            if '10001011' in error:break
            if attempt<2:
                time.sleep(1+attempt)
                try:bs.logout();bs.login()
                except Exception:pass
        finally:time.sleep(max(0,1.0-(time.monotonic()-began)))
    with connection() as db:
        db.execute('INSERT INTO response_history SELECT * FROM responses WHERE kind=? AND canonical=? AND api_code=? AND year=? AND quarter=?',
            (kind,canonical,api_code,year,quarter))
        db.execute('INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?,?,?,?)',
            (kind,canonical,api_code,year,quarter,json.dumps(fields),json.dumps(rows),datetime.now(timezone.utc).isoformat(),'error' if error else 'ok',error))
    if '10001011' in error:
        SERVICE_BLOCK.write_text(json.dumps(dict(error=error,observed_at=datetime.now(timezone.utc).isoformat(),
            action='Stop requests; supplier access must be resolved before resume'),ensure_ascii=False,indent=2),encoding='utf-8')
        raise RuntimeError(error)
    return 1,int(bool(error))

def collect_code(code):
    queries=errors=0
    symbol=('sh.' if code.endswith('.SH') else 'sz.')+code[:6]
    aliases=['sz.300114',symbol] if code=='302132.SZ' else [symbol]
    for api_code in aliases:
        start,end=('2012-01-01','2025-02-14') if api_code=='sz.300114' else ('2025-02-17','2025-12-31') if code=='302132.SZ' else ('2012-01-01','2025-12-31')
        a,b=fetch('pb',code,api_code,start=start,end=end);queries+=a;errors+=b
    for year in range(2012,2026):
        for quarter in [1,2,3,4]:
            for kind in ['profit','cash_flow','growth']:
                for api_code in aliases:
                    if code=='302132.SZ' and api_code==symbol and year<2024:continue
                    a,b=fetch(kind,code,api_code,year,quarter);queries+=a;errors+=b
    return dict(code=code,new_queries=queries,errors=errors)

def main():
    import pandas as pd
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=1,choices=[1]);args=parser.parse_args()
    setup()
    if SERVICE_BLOCK.exists():raise RuntimeError('BaoStock access blocked; cached data retained, no API requests sent')
    codes=sorted(pd.read_csv(BASE/'constituents/historical_constituents.csv',dtype=str).ts_code.unique())
    assert len(codes)==658
    manifest=OUT/'protected_prices.json'
    if not manifest.exists():
        paths=list((BASE/'merged').rglob('*.parquet'))+list((BASE/'constituents').rglob('*.csv'))+list((BASE/'index').glob('*.csv'))
        def digest(p):
            with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
        manifest.write_text(json.dumps({str(p.relative_to(BASE)):digest(p) for p in paths},ensure_ascii=False),encoding='utf-8')
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        futures={pool.submit(collect_code,c):c for c in codes}
        for i,future in enumerate(as_completed(futures),1):
            try:result=future.result()
            except Exception as exc:result=dict(code=futures[future],errors=1,error=str(exc))
            results.append(result)
            pd.DataFrame(results).to_csv(OUT/'download_progress.csv',index=False,encoding='utf-8-sig')
            if i%10==0 or i==len(codes):print(f'Financial codes {i}/{len(codes)}, errors {sum(r["errors"] for r in results)}',flush=True)
    initialize()
    for code in ['600519.SH','000001.SZ','600518.SH','002450.SZ','302132.SZ']:
        for year,q in [(2015,4),(2020,4),(2024,4)]:
            fetch('dupont',code,('sh.' if code.endswith('.SH') else 'sz.')+code[:6],year,q)
    import baostock as bs
    bs.logout()

if __name__=='__main__':main()

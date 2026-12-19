from pathlib import Path
import sys, os, json, socket, time, traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'.packages'))
import requests
import pandas as pd

def main():
    (HERE/'logs').mkdir(exist_ok=True)
    (HERE/'constituents/source').mkdir(parents=True,exist_ok=True)
    rows=[]
    def run(name, action):
        start=time.time()
        try:
            value=action()
            message=str(value)
            ok=True
        except Exception as exc:
            message=f'{type(exc).__name__}: {exc}'
            ok=False
        row={'source':name,'ok':ok,'message':message[:1800],'seconds':round(time.time()-start,2)}
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        (HERE/'logs/source_probes.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    token=os.getenv('TUSHARE_TOKEN')
    path=Path.home()/'.tushare.token.csv'
    if not token and path.exists():
        token=pd.read_csv(path).iloc[0,0]
    def tushare():
        import tushare as ts
        if not token:
            raise RuntimeError('No TUSHARE_TOKEN or standard token file. Account permission cannot be tested.')
        x=ts.pro_api(token).index_weight(index_code='000300.SH',start_date='20150101',end_date='20150131')
        x.to_csv(HERE/'constituents/source/tushare_201501.csv',index=False)
        return f'rows={len(x)}'
    run('Tushare index_weight',tushare)
    try:
        import akshare as ak
        run('AKShare version',lambda:ak.__version__)
        run('AKShare index_stock_hist availability',lambda: getattr(ak,'index_stock_hist'))
        # A historical API capability check. Latest constituents are never used.
        def quote():
            x=ak.stock_zh_a_hist_em(symbol='000001',period='daily',start_date='20150105',end_date='20150109',adjust='')
            (HERE/'daily_prices').mkdir(exist_ok=True)
            x.to_csv(HERE/'daily_prices/probe_000001_201501.csv',index=False,encoding='utf-8-sig')
            return f'rows={len(x)}, columns={list(x)}'
        # Keep all requests bounded, including requests hidden in AKShare.
        original=requests.sessions.Session.request
        def bounded(self,method,url,**kw):
            kw.setdefault('timeout',12)
            return original(self,method,url,**kw)
        requests.sessions.Session.request=bounded
        run('AKShare historical unadjusted prices',quote)
    except Exception as exc:
        run('AKShare import',lambda: (_ for _ in ()).throw(exc))
    socket.setdefaulttimeout(8)
    def bao():
        import baostock as bs
        result=bs.login()
        if result.error_code!='0': raise RuntimeError(result.error_msg)
        try:
            r=bs.query_hs300_stocks(date='2015-01-05')
            if r.error_code!='0': raise RuntimeError(r.error_msg)
            rows=[]
            while r.next(): rows.append(r.get_row_data())
            pd.DataFrame(rows,columns=r.fields).to_csv(HERE/'constituents/source/baostock_20150105.csv',index=False)
            return f'rows={len(rows)}'
        finally: bs.logout()
    run('BaoStock historical constituents',bao)
    base='https://raw.githubusercontent.com/dongzhaohe321418-lab/csi300-spmo-index/c85b24f1f6ed69e8b615ebbe42f7e66b29b4c830/'
    for name in ['data/processed/csi300_membership_intervals.csv','data/processed/csi300_adjustment_events.csv','data/processed/csi300_reconstruction_audit.csv','src/universe.py']:
        def get(name=name):
            r=requests.get(base+name,timeout=15);r.raise_for_status()
            (HERE/'constituents/source'/Path(name).name).write_bytes(r.content)
            return f'HTTP {r.status_code}, bytes={len(r.content)}; community reconstruction, requires independent verification'
        run('Frozen reconstruction '+name,get)

if __name__=='__main__': main()

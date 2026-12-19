import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import socket
import pandas as pd
import requests

from eight_factor_sources import ROOT

CSI_PERFORMANCE="https://www.csindex.com.cn/csindex-home/perf/index-perf"
K_FIELDS="date,code,open,high,low,close,volume,amount,turn,tradestatus,isST,pbMRQ"
REPORTS={"profit":("query_profit_data",{"roeAvg","netProfit"}),
         "cash_flow":("query_cash_flow_data",{"CFOToNP"}),
         "growth":("query_growth_data",{"YOYPNI"})}

def receive(result):
    if result.error_code!="0":
        raise RuntimeError(f"BaoStock {result.error_code} {result.error_msg}")
    rows=[]
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code!="0":
        raise RuntimeError(f"BaoStock {result.error_code} {result.error_msg}")
    return pd.DataFrame(rows,columns=result.fields)

def request_json(url, params):
    response=requests.get(url,params=params,timeout=25)
    response.raise_for_status()
    reply=response.json()
    if not reply.get("data"):
        raise RuntimeError(f"No data returned for {response.url}")
    return response.url,reply

def query_official(destination,a,b):
    def fetch(job):
        code,y=job
        params={"indexCode":code,"startDate":f"{y}0101","endDate":f"{y}1231"}
        url,reply=request_json(CSI_PERFORMANCE,params)
        if not all(x["indexCode"]==code for x in reply["data"]):
            raise ValueError("Unexpected index code")
        return code,dict(year=y,url=url,response=reply)
    tasks=[(c,y) for c in ("000300","H00300") for y in range(a,b+1)]
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(fetch,tasks))
    for code in ("000300","H00300"):
        (destination/f"csindex_{code}_official.json").write_text(
            json.dumps([v for k,v in results if k==code],ensure_ascii=False),encoding="utf8")

def bao_query(destination,codes,a,b,membership_queries):
    import baostock as bs
    socket.setdefaulttimeout(25)
    status=bs.login()
    if status.error_code!="0":
        raise RuntimeError(status.error_msg)
    try:
        first,last=f"{a}-01-01",f"{b}-12-31"
        for code in codes:
            api=code[-2:].lower()+"."+code[:6]
            sub=destination/code
            sub.mkdir(exist_ok=True)
            k=receive(bs.query_history_k_data_plus(api,K_FIELDS,start_date=first,end_date=last,frequency="d",adjustflag="3"))
            k.to_parquet(sub/"quotes_unadjusted.parquet",index=False)
            a1=receive(bs.query_adjust_factor(code=api,start_date=first,end_date=last))
            a1.to_parquet(sub/"adjustment_events.parquet",index=False)
            for dataset,(method,wanted) in REPORTS.items():
                query=getattr(bs,method)
                allrows=[]
                for year in range(a,b+1):
                    for quarter in range(1,5):
                        result=receive(query(code=api,year=year,quarter=quarter))
                        allrows.append(result[[c for c in result if c in wanted|{"code","pubDate","statDate"}]]
                          .assign(canonical_code=code,request_api_code=api,requested_year=year,requested_quarter=quarter))
                pd.concat(allrows,ignore_index=True).to_parquet(sub/f"{dataset}.parquet",index=False)
        receive(bs.query_trade_dates(start_date=first,end_date=last)).to_csv(destination/"calendar.csv",index=False)
        receive(bs.query_stock_basic()).to_csv(destination/"security_master.csv",index=False)
        if membership_queries:
            for day in pd.date_range(first,last,freq="ME"):
                members=receive(bs.query_hs300_stocks(day=day.strftime("%Y-%m-%d")))
                members.to_csv(destination/f"members_{day.date()}.csv",index=False)
    finally:
        bs.logout()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-year",type=int,default=2015)
    parser.add_argument("--to-year",type=int,default=2025)
    for flag in ("index","notices","all-report-stocks","membership"):
        parser.add_argument("--"+flag,action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT.parent/"refetched")
    parser.add_argument("--stock",nargs="+")
    args=parser.parse_args()
    if not (args.index or args.stock or args.all_report_stocks or args.membership or args.notices):
        parser.error("Select at least one query.")
    if not 1990<=args.from_year<=args.to_year<=date.today().year:
        parser.error("Invalid range.")
    path=args.output.resolve()
    if path == ROOT.resolve() or ROOT.resolve() in path.parents:
        parser.error("Use a directory outside the frozen snapshot.")
    path.mkdir(parents=True,exist_ok=True)
    codes=set(args.stock or [])
    if args.all_report_stocks:
        codes.update(pd.read_csv(ROOT/"constituents/historical_constituents.csv").ts_code)
    for c in codes:
        if not (len(c)==9 and c[:6].isdigit() and c[6:] in {".SH",".SZ"}):
            parser.error(f"Invalid stock code {c}")
    if args.index:
        query_official(path,args.from_year,args.to_year)
    if args.notices:
        records=pd.read_csv(ROOT/"constituents/adjustment_events_verified.csv")
        for aid in records.ann_id.unique():
            _,reply=request_json("https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById",{"id":str(aid)})
            (path/f"notice_{aid}.json").write_text(json.dumps(reply,ensure_ascii=False),encoding="utf8")
    if codes or args.membership:
        bao_query(path,sorted(codes),args.from_year,args.to_year,args.membership)
    print(path)

if __name__=="__main__":
    main()

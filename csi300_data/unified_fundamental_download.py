"""Single-connection resumable fundamental downloads with a durable wire-request budget."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import defaultdict
import sys,json,time,sqlite3,socket,hashlib,os,msvcrt
sys.dont_write_bytecode=True
import pandas as pd
import numpy as np

BASE=Path(__file__).resolve().parent;FIN=BASE/'financial_data';OUT=FIN/'unified_download'
TZ=timezone(timedelta(hours=8));LIMIT=45000
API={'profit':'query_profit_data','cash_flow':'query_cash_flow_data','growth':'query_growth_data'}
METRICS={'profit':['roeAvg','netProfit'],'cash_flow':['CFOToNP','CFOToOR','CFOToGr'],'growth':['YOYPNI','YOYNI','YOYEPSBasic','YOYEquity']}
class Blocked(BaseException):pass
class Budget(BaseException):pass
class PauseTransport(BaseException):pass
def now():return datetime.now(timezone.utc).isoformat()
def today():return datetime.now(TZ).date().isoformat()
def key(*x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()[:24]
def numeric(x):
    try:
        v=float(x);return v if np.isfinite(v) else np.nan
    except (ValueError,TypeError):return np.nan

class Runner:
    def __init__(self):
        OUT.mkdir(exist_ok=True)
        self.lock=(OUT/'single_connection.lock').open('a+b');self.lock.seek(0);self.lock.write(b'0');self.lock.flush();self.lock.seek(0)
        msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
        self.db=sqlite3.connect(OUT/'download.sqlite',timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS wire_calls(id INTEGER PRIMARY KEY,china_date TEXT,time TEXT,task_id TEXT,method TEXT,phase TEXT);
        CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,kind TEXT,code TEXT,api TEXT,year INTEGER,quarter INTEGER,start TEXT,end TEXT,status TEXT,attempts INTEGER DEFAULT 0,error TEXT DEFAULT '');
        CREATE TABLE IF NOT EXISTS responses(id INTEGER PRIMARY KEY,task_id TEXT,kind TEXT,code TEXT,api TEXT,year INTEGER,quarter INTEGER,start TEXT,end TEXT,fields_json TEXT,rows_json TEXT,time TEXT,status TEXT,error TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,time TEXT,event TEXT,detail TEXT);''');self.db.commit()
        self.db.execute('CREATE INDEX IF NOT EXISTS wire_date ON wire_calls(china_date)')
        self.db.execute('CREATE INDEX IF NOT EXISTS task_status ON tasks(status,kind,attempts,id)');self.db.commit()
        self.current='login';self.last_send=0.;self.transport_failures=0
        self.old=sqlite3.connect((FIN/'raw_api.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        self.old_ok={(k,c,a,y,q) for k,c,a,y,q in self.old.execute("select kind,canonical,api_code,year,quarter from responses where status='ok'")}
        self.pb_known=defaultdict(set)
        for c,fs,rs in self.old.execute("select canonical,fields_json,rows_json from responses where kind='pb'"):
            f=json.loads(fs)
            for r in json.loads(rs):self.pb_known[c].add(r[f.index('date')])
        for c,fs,rs in self.db.execute("select code,fields_json,rows_json from responses where kind='pb'"):
            f=json.loads(fs)
            for r in json.loads(rs):self.pb_known[c].add(r[f.index('date')])
        self.calendar=pd.read_csv(BASE/'trading_status/calendar.csv',dtype=str)
        self.days=pd.DatetimeIndex(pd.to_datetime(self.calendar.loc[self.calendar.is_trading_day.eq('1'),'calendar_date']))
        self.expected=pd.read_parquet(FIN/'PB_constituent_scope/PB_missing_required_dates.parquet')
        self.expected.date=pd.to_datetime(self.expected.date)
        self.event('start','Single connection; China-date shared wire budget; original cache read-only')
        self.queue()
    def event(self,event,detail):
        with self.db:self.db.execute('insert into events(time,event,detail) values(?,?,?)',(now(),event,detail))
    def state(self,phase,**extra):
        counts=dict(self.db.execute('select status,count(*) from tasks group by status').fetchall())
        value=dict(phase=phase,time=now(),tasks=counts,wire_calls_today=self.db.execute('select count(*) from wire_calls where china_date=?',(today(),)).fetchone()[0],
            daily_limit=LIMIT,original_data_unchanged=True,**extra)
        tmp=OUT/'status.tmp';tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(OUT/'status.json')
        return value
    def add(self,kind,c,a,y=0,q=0,start='',end=''):
        tid=key(kind,c,a,y,q,start,end)
        if kind!='pb' and (kind,c,a,y,q) in self.old_ok:return
        with self.db:self.db.execute("insert or ignore into tasks values(?,?,?,?,?,?,?,?,?,0,'')",(tid,kind,c,a,int(y),int(q),start,end,'pending'))
    def queue(self):
        pb=pd.read_csv(FIN/'PB_constituent_scope/PB_missing_requests.csv',dtype=str)
        assert len(pb)==649
        for r in pb.itertuples():self.add('pb',r.code,r.api_code,start=r.start_date,end=r.end_date)
        core=pd.read_csv(FIN/'local_request_audit/core_pending_requests.csv',dtype=str,keep_default_na=False)
        for r in core[core.dataset.isin(API)].itertuples():
            y,q=int(float(r.year)),int(float(r.quarter));assert (y,q)>=(2015,3) and (y,q)<=(2025,3)
            self.add(r.dataset,r.code,r.api_code,y,q)
        self.event('queue',json.dumps(dict(self.db.execute('select kind,count(*) from tasks group by kind'))))
    def close_socket(self):
        import baostock.common.context as ctx
        s=getattr(ctx,'default_socket',None)
        if s:
            try:s.close()
            except Exception:pass
            ctx.default_socket=None
    def install_counter(self):
        import baostock.util.socketutil as su
        import baostock.common.context as ctx
        import baostock.common.contants as cons
        original_connect=su.SocketUtil.connect;original_send=su.send_msg;runner=self
        class CountedSocket:
            def __init__(self,s):self.s=s
            def send(self,data):
                time.sleep(max(0,.4-(time.monotonic()-runner.last_send)))
                date=today()
                with runner.db:
                    n=runner.db.execute('select count(*) from wire_calls where china_date=?',(date,)).fetchone()[0]
                    if n>=LIMIT:raise Budget('Daily safety quota reached before sending')
                    msg=data.decode('utf-8',errors='replace');body=msg[cons.MESSAGE_HEADER_LENGTH:];method=body.split(cons.MESSAGE_SPLIT)[0]
                    cursor=runner.db.execute('insert into wire_calls(china_date,time,task_id,method,phase) values(?,?,?,?,?)',(date,now(),runner.current,method,'reserved_before_send'))
                self.s.sendall(data);runner.last_send=time.monotonic()
                with runner.db:runner.db.execute("update wire_calls set phase='sent' where id=?",(cursor.lastrowid,))
                return len(data)
            def recv(self,n):
                data=self.s.recv(n)
                if not data:raise RuntimeError('Socket closed during response; do not assume end of pagination')
                return data
            def __getattr__(self,name):return getattr(self.s,name)
        def connect(obj):
            runner.close_socket();original_connect(obj)
            s=getattr(ctx,'default_socket',None)
            if s is not None:ctx.default_socket=CountedSocket(s)
        def send(msg):
            result=original_send(msg)
            if result is None:raise RuntimeError('Empty transport response; pagination not assumed complete')
            body=result[cons.MESSAGE_HEADER_LENGTH:];code=body.split(cons.MESSAGE_SPLIT)[0]
            if code=='10001011':raise Blocked('10001011: 黑名单用户，请与管理员联系')
            return result
        su.SocketUtil.connect=connect;su.send_msg=send;socket.setdefaulttimeout(30)
        return CountedSocket
    def login(self):
        import baostock as bs
        self.current='login'
        r=bs.login()
        self.event('login_result',r.error_code+':'+r.error_msg)
        if r.error_code!='0':raise PauseTransport('Login failed: '+r.error_code+':'+r.error_msg)
    def remaining_pb(self,t):
        _,_,c,_,_,_,left,right,*_=t
        dates=self.expected.loc[self.expected.code.eq(c)&self.expected.date.between(left,right),'date']
        return [d for d in dates if str(d.date()) not in self.pb_known[c]]
    def run_task(self,t):
        import baostock as bs
        tid,kind,c,a,y,q,left,right,status,attempts,error=t
        if kind!='pb' and ((kind,c,a,y,q) in self.old_ok):
            with self.db:self.db.execute("update tasks set status='reused_original' where id=?",(tid,))
            return
        remaining=self.remaining_pb(t) if kind=='pb' else []
        if kind=='pb' and not remaining:
            with self.db:self.db.execute("update tasks set status='ok' where id=?",(tid,))
            return
        if kind=='pb':
            # After an interrupted page, limit the retry to the first contiguous still-missing part.
            positions={d:i for i,d in enumerate(self.days)};segment=[remaining[0]]
            for d in remaining[1:]:
                if positions[d]!=positions[segment[-1]]+1:break
                segment.append(d)
            left,right=str(segment[0].date()),str(segment[-1].date())
        fields=[];rows=[];failure='';result_status='error';self.current=tid;interrupt=None
        try:
            r=bs.query_history_k_data_plus(a,'date,code,pbMRQ,tradestatus',start_date=left,end_date=right,frequency='d',adjustflag='3') if kind=='pb' else getattr(bs,API[kind])(code=a,year=y,quarter=q)
            if r.error_code!='0':raise RuntimeError(r.error_code+':'+r.error_msg)
            fields=list(r.fields)
            while r.next():
                row=r.get_row_data();rows.append(row)
            if r.error_code!='0':raise RuntimeError(r.error_code+':'+r.error_msg)
            result_status='ok' if rows else 'empty'
        except (Budget,Blocked) as exc:failure=str(exc);interrupt=exc;result_status='interrupted'
        except Exception as exc:failure=f'{type(exc).__name__}: {exc}';result_status='error'
        finally:
            with self.db:self.db.execute('insert into responses(task_id,kind,code,api,year,quarter,start,end,fields_json,rows_json,time,status,error) values(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (tid,kind,c,a,y,q,left,right,json.dumps(fields),json.dumps(rows),now(),result_status,failure))
        if kind=='pb' and rows:
            codeindex=fields.index('code');dateindex=fields.index('date')
            assert all(row[codeindex]==a for row in rows)
            self.pb_known[c].update(row[dateindex] for row in rows)
        if interrupt is not None:
            with self.db:self.db.execute("update tasks set status='pending',error=? where id=?",(failure,tid))
            raise interrupt
        attempts+=1
        if kind=='pb' and result_status in ('ok','empty'):
            returned={row[fields.index('date')] for row in rows}
            expected=[d for d in self.remaining_pb(t) if left<=str(d.date())<=right]
            if expected:result_status='source_gap' if rows else 'empty'
            elif self.remaining_pb(t):result_status='pending'
        final_status=result_status if result_status!='error' or attempts>=3 else 'retry'
        with self.db:self.db.execute('update tasks set status=?,attempts=?,error=? where id=?',(final_status,attempts,failure,tid))
        if result_status=='error':
            self.transport_failures+=1;self.event('request_error',failure)
            if self.transport_failures>=5:raise PauseTransport('Five consecutive failed queries; stop rather than repeatedly reconnect')
            time.sleep(5*attempts);self.login()
        else:self.transport_failures=0
    def backup(self):
        # Conditional startup/pre-IPO supplements only when no core/cached primary value was public.
        combined=self.financial_records();membership=pd.read_csv(BASE/'constituents/historical_constituents.csv',dtype=str).fillna('')
        signals=pd.Series(self.days[self.days>='2016-01-01'],index=self.days[self.days>='2016-01-01']).resample('ME').last().dropna()
        needed=0
        for c,g in membership.groupby('ts_code'):
            active=[s for s in signals if any(r.start_date<=str(s.date()) and (not r.end_date or str(s.date())<r.end_date) for r in g.itertuples())]
            if not active:continue
            first=active[0]
            for k,metric in [('profit','roeAvg'),('cash_flow','CFOToNP'),('growth','YOYPNI')]:
                rs=combined.get((k,c),[])
                if any(r['published']<first and np.isfinite(numeric(r.get(metric))) for r in rs):continue
                if first.year==2016:
                    periods=pd.period_range('2014Q4','2015Q2',freq='Q')[::-1]
                else:
                    master=pd.read_csv(BASE/'trading_status/security_master.csv',dtype=str).fillna('')
                    symbol=('sh.' if c.endswith('.SH') else 'sz.')+c[:6]
                    row=master[master.code.eq(symbol)]
                    if row.empty:continue
                    before=pd.Period(pd.Timestamp(row.iloc[0].ipoDate),freq='Q')-1
                    periods=pd.period_range(max(pd.Period('2015Q3'),before-3),before,freq='Q')[::-1]
                for p in periods:
                    if p.year>2025 or (p.year==2025 and p.quarter==4):continue
                    a=('sh.' if c.endswith('.SH') else 'sz.')+c[:6]
                    if c=='302132.SZ' and p<pd.Period('2024Q4'):a='sz.300114'
                    if (k,c,a,p.year,p.quarter) in self.old_ok:continue
                    task=key(k,c,a,p.year,p.quarter,'','')
                    previous=self.db.execute('select status from tasks where id=?',(task,)).fetchone()
                    if previous:continue
                    self.add(k,c,a,p.year,p.quarter);needed+=1;break
        return needed
    def financial_records(self):
        result=defaultdict(list)
        streams=[self.old.execute("select kind,canonical,api_code,fields_json,rows_json,fetched_at from responses where status='ok' and kind!='pb'"),
            self.db.execute("select kind,code,api,fields_json,rows_json,time from responses where status in ('ok','empty') and kind!='pb'")]
        for stream in streams:
            for k,c,a,fs,rs,tm in stream:
                for row in json.loads(rs):
                    r=dict(zip(json.loads(fs),row));pub=pd.to_datetime(r.get('pubDate'),errors='coerce');stat=pd.to_datetime(r.get('statDate'),errors='coerce')
                    if pd.isna(pub) or pd.isna(stat) or pub<stat:continue
                    r.update(published=pub,report=stat,source_api_code=a,retrieved_at=tm);result[(k,c)].append(r)
        return result
    def work(self):
        self.install_counter();self.state('validating_single_login')
        if self.db.execute('select count(*) from wire_calls where china_date=?',(today(),)).fetchone()[0]>=LIMIT:
            date=today();self.state('waiting_for_next_China_date')
            while today()==date:time.sleep(30)
        self.login()
        self.event('connectivity_validated','One successful login; no separate repeated probe')
        processed=0
        while True:
            t=self.db.execute("select * from tasks where status in ('pending','retry') order by case kind when 'pb' then 0 else 1 end,attempts,id limit 1").fetchone()
            if not t:
                if self.backup():continue
                break
            try:self.run_task(t)
            except Budget:
                self.close_socket();self.state('waiting_for_next_China_date');date=today()
                while today()==date:time.sleep(30)
                self.login();continue
            processed+=1
            if processed%25==0:print(json.dumps(self.state('downloading'),ensure_ascii=True),flush=True)
        self.current='logout'
        import baostock as bs
        try:bs.logout()
        except Budget:self.close_socket()
        self.export()
    def export(self):
        self.state('exporting_and_matching')
        exp=OUT/'results';exp.mkdir(exist_ok=True);raw={k:[] for k in ['pb',*API]}
        streams=[self.old.execute("select kind,canonical,api_code,fields_json,rows_json,fetched_at,status from responses"),
            self.db.execute('select kind,code,api,fields_json,rows_json,time,status from responses')]
        seen_pb=set()
        for stream in streams:
            for k,c,a,fs,rs,tm,st in stream:
                if k not in raw:continue
                if k!='pb' and st not in ('ok','empty'):continue
                for row in json.loads(rs):
                    r=dict(zip(json.loads(fs),row))
                    if k=='pb':
                        ident=(c,r.get('date'))
                        if ident in seen_pb:continue
                        seen_pb.add(ident)
                    r.update(canonical_code=c,request_api_code=a,retrieved_at=tm,download_status=st,source='BaoStock');raw[k].append(r)
        frames={k:pd.DataFrame(v) for k,v in raw.items()}
        for k,f in frames.items():f.to_csv(exp/(k+'_raw.csv'),index=False,encoding='utf-8-sig')
        financial=self.financial_records();pb_lookup={(r['canonical_code'],r['date']):r for r in raw['pb']}
        pb_accept=[]
        for t in pd.read_csv(FIN/'PB_constituent_scope/PB_missing_requests.csv',dtype=str).itertuples():
            wanted=self.expected.loc[self.expected.code.eq(t.code)&self.expected.date.between(t.start_date,t.end_date),'date']
            records=[pb_lookup.get((t.code,str(d.date()))) for d in wanted]
            pb_accept.append(dict(code=t.code,start_date=t.start_date,end_date=t.end_date,expected=len(wanted),
                returned=sum(v is not None for v in records),numeric=sum(v is not None and np.isfinite(numeric(v.get('pbMRQ'))) for v in records),
                positive=sum(v is not None and numeric(v.get('pbMRQ'))>0 for v in records),
                missing=sum(v is None for v in records),trade_state_conflicts=sum(v is not None and v.get('tradestatus')=='0' for v in records)))
        pd.DataFrame(pb_accept).to_csv(exp/'PB_649_task_acceptance.csv',index=False,encoding='utf-8-sig')
        old_month=pd.read_csv(FIN/'PB_constituent_scope/monthly_PB_check_132.csv',dtype=str,keep_default_na=False)
        months=old_month[old_month.within_research_period.eq('True')&old_month.is_CSI300_member.eq('True')]
        panel=[]
        for old in months.to_dict('records'):
            c=old['code'];sig=pd.Timestamp(old['signal_date']);quote=pb_lookup.get((c,old['signal_date']),{})
            pv=numeric(quote.get('pbMRQ'));r=dict(code=c,signal_date=old['signal_date'],pbMRQ=pv,BP_candidate=1/pv if pv>0 and old['PB_required']=='True' else np.nan,
                PB_required=old['PB_required'],suspended_or_nontrading=old['has_verified_normal_trade']!='True',
                pb_zero=bool(pv==0),pb_negative=bool(pv<0),PB_missing=not np.isfinite(pv),strict_PIT_certified=False)
            nextday=self.days[self.days>sig]
            if not len(nextday):
                existing=pd.read_csv(BASE.parent/'code/data/csi300_daily.csv',usecols=['date']);nextday=pd.DatetimeIndex(pd.to_datetime(existing.date));nextday=nextday[nextday>sig]
            r['next_execution_date']=str(nextday[0].date()) if len(nextday) else ''
            r['PB_category']='suspended_or_no_trade' if old['PB_required']!='True' else 'not_returned' if not quote else 'field_missing' if not np.isfinite(pv) else 'nonpositive' if pv<=0 else 'valid_positive'
            for k,metrics in METRICS.items():
                eligible=[v for v in financial.get((k,c),[]) if v['published']<sig and v['report']<=sig]
                latest=max(eligible,key=lambda v:(v['report'],v['published'])) if eligible else None
                for metric in metrics:
                    valid=[v for v in eligible if np.isfinite(numeric(v.get(metric)))];v=max(valid,key=lambda v:(v['report'],v['published'])) if valid else None
                    r[metric+'_candidate']=numeric(v.get(metric)) if v else np.nan
                    r[metric+'_statDate']=v.get('statDate','') if v else '';r[metric+'_pubDate']=v.get('pubDate','') if v else ''
                    r[metric+'_lag_days']=(sig-v['published']).days if v else np.nan
                    r[metric+'_report_age_days']=(sig-v['report']).days if v else np.nan
                    r[metric+'_carried_older_report']=bool(v and latest and v['report']<latest['report'])
            r['cash_flow_basis']='YTD ratios; no standalone quarter or TTM conversion'
            r['PIT_risk']='Publication filtering only; historical first-disclosure versions not certified'
            panel.append(r)
        panel=pd.DataFrame(panel);assert len(panel)==36000
        panel.to_parquet(exp/'monthly_120_member_candidates.parquet',index=False)
        panel.to_csv(exp/'monthly_120_member_candidates.csv',index=False,encoding='utf-8-sig')
        for col in panel:
            if col.endswith('_pubDate'):
                d=pd.to_datetime(panel[col],errors='coerce');assert (d.isna()|d.lt(pd.to_datetime(panel.signal_date))).all()
        candidate=[c for c in panel if c.endswith('_candidate')]
        panel.groupby('signal_date')[candidate].count().to_csv(exp/'monthly_field_coverage.csv',encoding='utf-8-sig')
        coverage=[]
        codes=pd.read_csv(BASE/'constituents/historical_constituents.csv',dtype=str).ts_code.unique()
        master=pd.read_csv(FIN/'PB_constituent_scope/security_scope_summary.csv',dtype=str,keep_default_na=False).set_index('code')
        logical_status=defaultdict(list)
        for k,c,a,y,q in self.old_ok:logical_status[(k,c,y,q)].append('cached_success')
        for k,c,y,q,st in self.db.execute('select kind,code,year,quarter,status from tasks'):logical_status[(k,c,y,q)].append(st)
        for k in API:
            for c in codes:
                rs=financial.get((k,c),[])
                for p in pd.period_range('2015Q3','2025Q3',freq='Q'):
                    found=[v for v in rs if v['report']==p.end_time.normalize()]
                    st=logical_status.get((k,c,p.year,p.quarter),[]);ipo=pd.Timestamp(master.loc[c,'ipoDate']);out=pd.to_datetime(master.loc[c,'outDate'],errors='coerce')
                    applicable=p.end_time.normalize()>=ipo and (pd.isna(out) or p.end_time.normalize()<out) and master.loc[c,'required_PB_days']!='0'
                    status='returned' if found else 'success_empty' if any(v in ('cached_success','empty') for v in st) else 'request_failed' if 'error' in st else 'outside_core_listing_scope' if not applicable else 'not_queried'
                    coverage.append(dict(kind=k,code=c,year=p.year,quarter=p.quarter,records=len(found),status=status,
                        target_present=any(np.isfinite(numeric(v.get(METRICS[k][0]))) for v in found)))
        pd.DataFrame(coverage).to_csv(exp/'quarterly_658_coverage.csv',index=False,encoding='utf-8-sig')
        for table in ['tasks','wire_calls','events']:
            pd.read_sql_query('select * from '+table,self.db).to_csv(exp/(table+'.csv'),index=False,encoding='utf-8-sig')
        dictionary=[dict(dataset=k,field=f,definition=('actual supplier disclosure date, not certified first vintage' if f=='pubDate' else 'reporting-period end' if f=='statDate' else 'raw BaoStock string; numeric candidate retained separately'),
            restriction='No raw imputation. Quarterly profits/cash ratios use cumulative basis; revisions unverified') for k,frame in frames.items() for f in frame.columns]
        pd.DataFrame(dictionary).to_csv(exp/'data_dictionary.csv',index=False,encoding='utf-8-sig')
        checks=pd.read_csv(FIN/'PB_constituent_scope/input_preservation.csv',dtype=str)
        for v in checks.itertuples():
            with (BASE.parent/v.path).open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
            assert h==v.sha256
        report=dict(raw_records={k:len(f) for k,f in frames.items()},monthly_rows=len(panel),research_months=120,
            PB_task_acceptance={'planned_top_level_tasks':649,'expected_missing_dates':len(self.expected),'remaining_unreturned':sum(v['missing'] for v in pb_accept)},
            task_status=dict(self.db.execute('select status,count(*) from tasks group by status')),daily_wire_calls=dict(self.db.execute('select china_date,count(*) from wire_calls group by china_date')),
            strict_PIT_certified=False,original_files_unchanged=True,remaining_gaps_not_filled=True)
        (exp/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        self.state('finished_with_recorded_gaps' if any(k in report['task_status'] for k in ['error','source_gap']) else 'finished',summary=report)

def main():
    status_file=OUT/'status.json'
    if status_file.exists() and '--verify-restored-access' not in sys.argv:
        previous=json.loads(status_file.read_text(encoding='utf-8'))
        if previous.get('phase')=='access_blocked_no_retry':
            print('Previous verification returned 10001011. No network request sent; explicit access-revalidation invocation is required.',flush=True)
            return
    r=Runner()
    try:r.work()
    except Blocked as exc:
        r.close_socket();r.event('access_blocked',str(exc));print(json.dumps(r.state('access_blocked_no_retry',error=str(exc)),ensure_ascii=True),flush=True)
    except PauseTransport as exc:
        r.close_socket();r.event('transport_stopped',str(exc));print(json.dumps(r.state('transport_stopped',error=str(exc)),ensure_ascii=True),flush=True)
    except BaseException as exc:
        r.close_socket();r.event('stopped',str(exc));r.state('stopped_with_progress_saved',error=repr(exc));raise
    finally:r.db.close();r.old.close();r.lock.close()

if __name__=='__main__':main()

"""Rebuild 2015–2025 memberships forward from a dated 2015 anchor."""
from pathlib import Path
import sys,json,re,time,io,subprocess
import pandas as pd
import requests
from bs4 import BeautifulSoup
from collect_membership import write
HERE=Path(__file__).resolve().parent

def code_cell(value):
    text=re.sub(r'\s+','',str(value))
    if re.fullmatch(r'\d{1,6}(\.0)?',text):return text.split('.')[0].zfill(6)
    return ''

def official_sets(content,expected_add,expected_remove):
    try:tables=pd.read_html(io.StringIO(content))
    except ValueError:return False,'no HTML change table'
    return match_tables(tables,expected_add,expected_remove)

def match_tables(tables,expected_add,expected_remove):
    for table in tables:
        # Regular notices publish the CSI300 add/remove table before other indices.
        if table.shape[1]==4:
            remove={code_cell(x) for x in table.iloc[:,0]}-{''}
            add={code_cell(x) for x in table.iloc[:,2]}-{''}
            if remove==expected_remove and add==expected_add:return True,'exact four-column official table'
        # Corporate-event notices often combine index codes and their replacements.
        if table.shape[1]>=6:
            normalized=table.astype(str).map(lambda x:re.sub(r'\s+','',x))
            rows=table[normalized.apply(lambda s:s.str.contains('沪深300|000300',regex=True)).any(axis=1)]
            if len(rows):
                remove={code_cell(x) for x in rows.iloc[:,2]}-{''}
                add={code_cell(x) for x in rows.iloc[:,4]}-{''}
                if remove==expected_remove and add==expected_add:return True,'exact CSI300 rows in official table'
        # Official workbooks can insert blank/English-name columns.
        scoped=table
        if table.shape[1]>=6:
            names=table.iloc[:,:2].ffill().astype(str).map(lambda x:re.sub(r'\s+','',x))
            scoped=table[names.apply(lambda s:s.str.contains('沪深300|^000300$',regex=True)).any(axis=1)]
        for left in range(scoped.shape[1]):
            remove={code_cell(x) for x in scoped.iloc[:,left]}-{''}
            if remove!=expected_remove:continue
            for right in range(left+1,scoped.shape[1]):
                add={code_cell(x) for x in scoped.iloc[:,right]}-{''}
                if add==expected_add:return True,'exact official workbook code columns'
    return False,'official HTML fetched; table structure needs review'

def attachments(detail,folder,aid,expected_add,expected_remove):
    soup=BeautifulSoup(detail.get('content',''),'html.parser')
    urls=[e['fileUrl'] for e in detail.get('enclosureList',[]) if e.get('fileUrl')]
    urls += [a['href'] for a in soup.find_all('a',href=True) if re.search(r'\.(xlsx?|pdf)($|\?)',a['href'],re.I)]
    for number,url in enumerate(dict.fromkeys(urls)):
        suffix='.pdf' if '.pdf' in url.lower() else '.xlsx' if '.xlsx' in url.lower() else '.xls'
        path=folder/f'{aid}_{number}{suffix}'
        if not path.exists():
            r=requests.get(url,timeout=20);r.raise_for_status();path.write_bytes(r.content);time.sleep(.2)
        if suffix in ['.xls','.xlsx']:
            sheets=pd.read_excel(path,sheet_name=None,header=None,dtype=str)
            directional={}
            for title,table in sheets.items():
                if table.shape[1]<3:continue
                rows=table[table.iloc[:,:2].astype(str).map(lambda x:re.sub(r'\s+','',x)).apply(
                    lambda s:s.str.contains('沪深300|^000300$',regex=True)).any(axis=1)]
                values={code_cell(x) for x in rows.iloc[:,2]}-{''}
                if '调入' in title:directional['add']=values
                if '调出' in title:directional['remove']=values
            if directional.get('add')==expected_add and directional.get('remove')==expected_remove:
                return True,'exact official separate inclusion/exclusion worksheets'
            found,note=match_tables(list(sheets.values()),expected_add,expected_remove)
            if found:return True,note
        else:
            result=subprocess.run(['pdftotext','-layout',str(path),'-'],capture_output=True,check=True)
            text=result.stdout.decode('utf-8')
            (folder/f'{aid}_{number}.txt').write_text(text,encoding='utf-8')
            rows=[]
            for line in text.splitlines():
                codes=re.findall(r'(?<!\d)\d{6}(?!\d)',line)
                if len(codes)==2:rows.append(codes)
                if len(codes)>=3 and codes[0]=='000300':rows.append(codes[1:3])
            # Match an exact contiguous block of official PDF rows.
            size=len(expected_add)
            for first in range(len(rows)-size+1):
                block=rows[first:first+size]
                if {r[0] for r in block}==expected_remove and {r[1] for r in block}==expected_add:
                    return True,'exact contiguous official PDF change rows'
    return False,'official attachments retrieved; table requires review'

def main():
    events=pd.read_csv(HERE/'constituents/adjustment_events.csv',dtype=str).fillna('')
    events['code']=events.code.str.zfill(6)
    master=pd.read_csv(HERE/'trading_status/security_master.csv',dtype=str).fillna('').set_index('code')
    cal=pd.read_csv(HERE/'trading_status/calendar.csv',dtype=str)
    days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_trading_day.eq('1'),'calendar_date']))
    days=days[days>='2015-01-01']
    event_checks=[]; verified=[]
    folder=HERE/'constituents/source/official';folder.mkdir(exist_ok=True)
    for (aid,effective),group in events.groupby(['ann_id','effective_date']):
        path=folder/f'{aid}.json'
        try:
            url='https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById'
            if path.exists():detail=json.loads(path.read_text(encoding='utf-8'))['data']
            else:
                r=requests.get(url,params={'id':aid},timeout=20);r.raise_for_status()
                response=r.json();detail=response['data']
                path.write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8');time.sleep(.2)
            content=detail.get('content','')
            text=BeautifulSoup(content,'html.parser').get_text(' ',strip=True)
            add=set(group.loc[group.action.eq('add'),'code']);remove=set(group.loc[group.action.eq('remove'),'code'])
            matches,note=official_sets(content,add,remove)
            if not matches:
                try:matches,note=attachments(detail,folder,aid,add,remove)
                except Exception as exc:note=f'attachment {type(exc).__name__}: {exc}'
            corrected=effective
            # Conditional delisting notices take effect on the legal delisting day,
            # not the day after their last trade or announcement publication.
            if ('退市之日' in text or '退市日' in text or '终止上市之日' in text) and len(remove):
                ends=[]
                for code in remove:
                    symbol=('sh.' if code.startswith('6') else 'sz.')+code
                    if symbol in master.index and master.loc[symbol,'outDate']:ends.append(master.loc[symbol,'outDate'])
                if len(set(ends))==1 and len(ends)==len(remove):corrected=ends[0]
            # The 2015 listing substitution is explicitly effective on IPO day.
            if effective=='2015-12-30' and add=={'001979'}:corrected='2015-12-30'
            event_checks.append(dict(ann_id=aid,publish_date=detail.get('publishDate'),title=detail.get('title'),
                original_effective_date=effective,effective_date=corrected,table_verified=matches,
                additions=len(add),removals=len(remove),method=note,source_url=f'{url}?id={aid}',
                conditional_delisting=('退市' in text),excerpt=text[:1000]))
            for row in group.to_dict('records'):
                row['effective_date']=corrected;row['official_table_verified']=matches
                row['official_source_url']=f'{url}?id={aid}';verified.append(row)
        except Exception as exc:
            event_checks.append(dict(ann_id=aid,original_effective_date=effective,effective_date=effective,
                table_verified=False,method=str(exc)))
            for row in group.to_dict('records'):
                row['official_table_verified']=False;row['official_source_url']='';verified.append(row)
        write(pd.DataFrame(event_checks),HERE/'audit/official_event_verification.csv')
    verified=pd.DataFrame(verified)
    write(verified,HERE/'constituents/adjustment_events_verified.csv')
    anchor=pd.read_csv(HERE/'constituents/source/baostock_20150105.csv',dtype=str)
    active={row.code[3:]:dict(name=row.code_name,start_date='2015-01-01',left_censored=True) for row in anchor.itertuples()}
    intervals=[];counts=[]
    for date,group in verified.groupby('effective_date',sort=True):
        removed=group[group.action.eq('remove')].drop_duplicates('code')
        added=group[group.action.eq('add')].drop_duplicates('code')
        for row in removed.itertuples():
            if row.code not in active:raise ValueError(f'Cannot remove nonmember {row.code} at {date}')
            old=active.pop(row.code)
            intervals.append(dict(code=row.code,**old,end_date=date))
        for row in added.itertuples():
            if row.code in active:raise ValueError(f'Cannot add current member {row.code} at {date}')
            active[row.code]=dict(name=row.name,start_date=date,left_censored=False)
        counts.append(dict(effective_date=date,count=len(active)))
        assert len(active)==300,f'Invalid membership count at {date}'
    for code,old in active.items():intervals.append(dict(code=code,**old,end_date=''))
    intervals=pd.DataFrame(intervals)
    intervals['ts_code']=intervals.code+intervals.code.map(lambda c:'.SH' if c.startswith('6') else '.SZ')
    intervals['source']='BaoStock dated 2015 anchor + official CSIndex notices; see event verification'
    write(intervals,HERE/'constituents/historical_constituents.csv')
    write(pd.DataFrame(counts),HERE/'audit/effective_date_counts.csv')
    monthly=pd.Series(days,index=days).resample('ME').last().dropna()
    daily=[];cross=[]
    for day in days:
        date=str(day.date())
        s=intervals[intervals.start_date.le(date)&(intervals.end_date.eq('')|intervals.end_date.gt(date))]
        assert len(s)==300 and s.code.nunique()==300
        daily.append(dict(date=date,count=len(s),unique=s.code.nunique()))
    write(pd.DataFrame(daily),HERE/'audit/daily_membership_counts.csv')
    for day in monthly:
        date=str(day.date())
        s=intervals[intervals.start_date.le(date)&(intervals.end_date.eq('')|intervals.end_date.gt(date))].copy()
        raw=HERE/'constituents/source/baostock_snapshots'/f'{date}.csv'
        b=pd.read_csv(raw,dtype=str)
        actual=set(b.code.str[3:]);canonical=set(s.code)
        cross.append(dict(date=date,baostock_only='|'.join(sorted(actual-canonical)),
                          canonical_only='|'.join(sorted(canonical-actual)),matched=actual==canonical))
        s['snapshot_date']=date;s['baostock_agrees']=actual==canonical
        write(s,HERE/'constituents/monthly_constituents'/f'{date[:7]}.csv')
    write(pd.DataFrame(cross),HERE/'audit/final_monthly_crosscheck.csv')
    result=dict(official_events=len(event_checks),verified_tables=sum(bool(x['table_verified']) for x in event_checks),
        corrected_dates=sum(x['effective_date']!=x['original_effective_date'] for x in event_checks),
        intervals=len(intervals),unique_stocks=intervals.ts_code.nunique(),
        shanghai=intervals.loc[intervals.ts_code.str.endswith('.SH'),'ts_code'].nunique(),
        shenzhen=intervals.loc[intervals.ts_code.str.endswith('.SZ'),'ts_code'].nunique(),
        monthly_snapshots=len(monthly),baostock_monthly_disagreements=sum(not x['matched'] for x in cross))
    (HERE/'audit/official_membership_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

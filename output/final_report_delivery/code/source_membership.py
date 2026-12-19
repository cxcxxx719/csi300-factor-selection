import pandas as pd
def membership_intervals(snapshot):
    f=pd.read_csv(snapshot/"constituents/source/baostock_20150105.csv",dtype=str)
    events=pd.read_csv(snapshot/"constituents/adjustment_events_verified.csv",dtype=str,keep_default_na=False)
    assert len(f)==f.code.nunique()==300
    assert events.official_table_verified.eq("True").all()
    active={r.code[3:]:"2015-01-01" for r in f.itertuples()}
    rows=[]
    for day,g in events.groupby("effective_date",sort=True):
        for code in g.loc[g.action.eq("remove"),"code"].unique():
            rows.append((code,active.pop(code),day))
        for row in g[g.action.eq("add")].drop_duplicates("code").itertuples():
            assert row.code not in active
            active[row.code]=day
        assert len(active)==300
    rows.extend((code,start,"") for code,start in active.items())
    result=pd.DataFrame(rows,columns=["code","start_date","end_date"])
    result["ts_code"]=result.code+result.code.map(lambda c:".SH" if c.startswith("6") else ".SZ")
    for c in ("start_date","end_date"):
        result[c]=pd.to_datetime(result[c])
    reference=pd.read_csv(snapshot/"constituents/historical_constituents.csv",dtype={"code":str},
                          parse_dates=["start_date","end_date"])
    fields=["ts_code","start_date","end_date"]
    pd.testing.assert_frame_equal(result[fields].sort_values(fields[:2],ignore_index=True),
                                  reference[fields].sort_values(fields[:2],ignore_index=True))
    return result

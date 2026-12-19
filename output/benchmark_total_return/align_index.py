from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

def save(x, name):
    x.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")


def csi(code):
    chunks=json.loads((OUT/f"csindex_{code}_official.json").read_text(encoding="utf-8"))
    x=pd.DataFrame([row for chunk in chunks for row in chunk["response"]["data"]])
    assert x.indexCode.eq(code).all()
    x["date"]=pd.to_datetime(x.tradeDate,format="%Y%m%d")
    return x.set_index("date",verify_integrity=True).sort_index()


def aligned_index():
    price=pd.read_csv(ROOT/"csi300_data/index/csi300_index.csv",parse_dates=["date"]).set_index("date",verify_integrity=True)
    official=csi("000300")
    total=csi("H00300")
    x=price[["open","close"]].add_prefix("price_").join(official[["open","close"]].add_prefix("official_price_")).join(
        total[["open","close"]].add_prefix("official_total_"))
    assert len(x)==len(price)
    assert np.isfinite(x.drop(columns="official_total_open")).all().all() and (x.drop(columns="official_total_open")>0).all().all()
    for mark in ("open","close"):
        assert (x["price_"+mark] - x["official_price_"+mark]).abs().max()<.00501
    x["implied_total_open"]=x.official_total_close*x.price_open/x.price_close
    x["total_open"]=x.official_total_open.combine_first(x.implied_total_open)
    x["open_source"]=np.where(x.official_total_open.notna(),"official","derived_from_close_and_price_intraday_ratio")
    x["implied_gap_bp"]=10000*(x.implied_total_open/x.official_total_open-1)
    assert x.implied_gap_bp.notna().sum()==345 and x.implied_gap_bp.abs().max()<.02
    save(x.reset_index(),"daily_benchmark_aligned")
    return x


if __name__ == '__main__':
    aligned_index()

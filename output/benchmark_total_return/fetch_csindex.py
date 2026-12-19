"""Cache official CSI historical levels by calendar year."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import requests

OUT = Path(__file__).resolve().parent
URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"

def fetch(task):
    code, year = task
    params = dict(indexCode=code, startDate=f"{year}0101", endDate=f"{year}1231")
    response = requests.get(URL, params=params, timeout=15)
    response.raise_for_status()
    raw = response.json()
    assert str(raw["code"]) == "200" and len(raw["data"]) > 200, (params, str(raw)[:200])
    assert all(d["indexCode"] == code and d["tradeDate"].startswith(str(year)) for d in raw["data"])
    return code, year, response.url, raw

if __name__ == "__main__":
    tasks = [(c,y) for c in ("000300","H00300") for y in range(2015,2026)]
    with ThreadPoolExecutor(5) as ex:
        result = list(ex.map(fetch,tasks))
    for code in ("000300","H00300"):
        rows = [dict(year=y, url=url, response=raw) for c,y,url,raw in result if c==code]
        (OUT/f"csindex_{code}_official.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf-8")
        print(code, sum(len(r["response"]["data"]) for r in rows), "sessions")

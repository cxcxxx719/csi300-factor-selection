from pathlib import Path
import sys
import numpy as np
import pandas as pd

FORMAL = Path(__file__).resolve().parents[1].with_name("20261217_final_historical_replay")
sys.path.insert(0, str(FORMAL / "code"))
import run_formal as formal
from diagnostics import mean_test
from inputs import KEY

v2 = formal.v2


def data():
    s,_,cal,marks,index=formal.load()
    s0,_,cal0,marks0,index0=v2.load()
    files = [formal.source.STAGING/"return_labels.parquet",formal.OUTPUT/"return_labels.parquet"]
    labels=[pd.read_parquet(path,columns=KEY+["start_execution","end_execution","open_return"]) for path in files]
    return [
        ("2019–2022","early",s0,labels[0],cal0,marks0,index0),
        ("2023–2025","late",s,labels[1],cal,marks,index),
    ]


def bounded(weights):
    n=len(weights)
    floor,cap=.5/n,1.5/n
    lo,hi=0.,float(cap/weights.min())
    for _ in range(60):
        mid=(lo+hi)/2
        if np.clip(mid*weights,floor,cap).sum()<1.:
            lo=mid
        else:
            hi=mid
    result=np.clip((lo+hi)/2*weights,floor,cap)
    np.testing.assert_allclose(result.sum(),1.,atol=1e-12)
    return result

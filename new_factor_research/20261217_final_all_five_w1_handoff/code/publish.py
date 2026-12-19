from hashlib import file_digest
import sys

import pandas as pd

from core import RUN,FIRST,FORMAL,ROLL,RESULTS,FACTORS,csv

SRC=FIRST/"results/screening"


def read(filename):
    return pd.read_csv(RESULTS/filename)


def candidate_evidence():
    single=pd.read_csv(SRC/"factor_coverage_and_single_factor.csv")
    fields=["factor","sample","split","usable_fraction_universe","months","stock_months","rank_ic_mean",
            "rank_ic_ratio","rank_ic_positive","rank_ic_bh_q","spread_mean"]
    csv(single[fields],RESULTS/"prediction"/"fifteen_factor_selection_evidence.csv")
    csv(single.loc[single.factor.isin(FACTORS),fields],RESULTS/"prediction"/"final_factor_selection_evidence.csv")
    corr=pd.read_csv(SRC/"factor_redundancy_summary.csv")
    csv(corr.loc[corr.factor_a.isin(FACTORS)&corr.factor_b.isin(FACTORS)],
        RESULTS/"prediction"/"five_factor_correlation.csv")
    sub=read("attribution/coalitions.csv")
    full=sub.loc[sub.factors.eq(5)].set_index("period")
    pair=sub.loc[sub.subset.eq("RMOM+BP+REV20")].set_index("period")
    result=(full[["annual_return","information_ratio","max_drawdown"]]
            -pair[["annual_return","information_ratio","max_drawdown"]])
    csv(result.add_prefix("full_minus_drop_both_").reset_index(),RESULTS/"attribution"/"both_cash_factors_removed.csv")


def manifest():
    local=[*sorted((RUN/"code").glob("*.py")),RUN/"config/model_lock.json",RUN/"requirements.txt",
           *sorted((RUN/"results").rglob("*"))]
    inputs=[
        FIRST/"data/staging/signal_panel.parquet",FORMAL/"data/staging/signal_panel.parquet",
        ROLL/"results/factor_weights.csv",ROLL/"results/rolling_training_months.csv",
        ROLL/"results/marginal_rank_ic_history.csv",SRC/"factor_coverage_and_single_factor.csv",
        SRC/"factor_redundancy_summary.csv"
    ]
    rows=[]
    for path in [*inputs,*local]:
        if not path.is_file():
            continue
        with path.open("rb") as f:
            rows.append(dict(path=path.relative_to(RUN.parents[1]).as_posix(),
                             sha256=file_digest(f,"sha256").hexdigest(), bytes=path.stat().st_size))
    csv(pd.DataFrame(rows),RUN/"manifest.csv")


if __name__=="__main__":
    if "--manifest-only" not in sys.argv:
        candidate_evidence()
    manifest()

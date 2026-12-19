from inputs import NAMES, SCREEN, csv
import numpy as np
import pandas as pd

def correlation_summary():
    raw = pd.read_csv(SCREEN / "factor_correlations_monthly.csv")
    pairs = raw.loc[raw.factor_a.map(NAMES.index).lt(raw.factor_b.map(NAMES.index))]
    table = pairs.groupby(["split", "method", "factor_a", "factor_b"], as_index=False).agg(
        mean_correlation=("corr", "mean"), median_correlation=("corr", "median"),
        sd_correlation=("corr", "std"), months=("corr", "count"), mean_stocks=("n", "mean"))
    overlap = pd.read_csv(SCREEN / "factor_top30_overlap_monthly.csv")
    overlap["split"] = np.where(pd.to_datetime(overlap.signal_date).dt.year.le(2020), "development", "validation")
    ov = overlap.groupby(["split","a","b"], as_index=False).agg(
        top30_overlap=("overlap", "mean"), top30_overlap_months=("overlap", "count")
    ).rename(columns={"a": "factor_a", "b": "factor_b"})
    csv(table.merge(ov, on=["split", "factor_a", "factor_b"], how="left", validate="many_to_one"),
        SCREEN / "factor_redundancy_summary.csv")

if __name__ == "__main__":
    correlation_summary()

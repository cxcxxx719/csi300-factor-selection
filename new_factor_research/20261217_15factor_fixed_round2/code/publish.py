from pathlib import Path
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"

def summary():
    pred = pd.read_csv(RESULTS / "marginal_prediction.csv")
    port = pd.read_csv(RESULTS / "marginal_portfolio.csv")
    rows = []
    for (model, scope), g in port.groupby(["model", "scope"], sort=False):
        if scope == "native":
            continue
        q = pred.loc[pred.model.eq(model) & pred.scope.eq(scope)].set_index("stage")
        b = g.set_index("stage")
        row = dict(model=model, base=g.base.iat[0], added_factor=g.added_factor.iat[0], scope=scope)
        for phase, period in (("development", "2019–2020"), ("validation", "2021–2022")):
            for name in ("prediction_months", "prediction_stock_months", "delta_rank_ic_mean",
                         "delta_rank_ic_hac_p", "delta_rank_ic_bh_q", "delta_spread_mean"):
                row[f"{phase}_{name}"] = q.at[phase, name]
            row[f"{phase}_delta_portfolio_cumulative"] = b.at[period, "delta_cumulative_return"]
        for name in ["delta_annual_return", "delta_annual_excess_return", "delta_information_ratio",
                     "delta_max_drawdown", "delta_tracking_error", "delta_annual_one_way_turnover",
                     "delta_fees_cny", "delta_monthly_net_hac_p", "delta_monthly_net_bh_q"]:
            row[f"full_{name}"] = b.at["full", name]
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "marginal_contribution_summary.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    summary()

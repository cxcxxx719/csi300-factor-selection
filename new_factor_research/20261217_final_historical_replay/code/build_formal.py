from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
THIRD = RUN.with_name("20261217_dynamic_round3")
FIRST = RUN.with_name("20261217_15factor_screen")
OUTPUT = RUN / "data/staging"
FIRST_OPEN = pd.Timestamp("2023-01-03")
LAST_OPEN = pd.Timestamp("2025-12-01")
FIRST_SIGNAL = pd.Timestamp("2022-12-30")
LAST_SIGNAL = pd.Timestamp("2025-10-31")

sys.path.insert(0, str(FIRST / "code"))
import inputs as source


def calendar(days, ends):
    first = pd.Series(days, index=days.to_period("M")).groupby(level=0).first()
    months = pd.period_range("2022-12", "2025-10", freq="M")
    result = pd.DataFrame(
        dict(signal_date=ends.reindex(months).to_numpy(), execution_date=first.reindex(months+1).to_numpy(),
             end_execution=first.reindex(months+2).to_numpy())
    )
    assert len(result) == 35
    assert result.signal_date.iloc[0] == FIRST_SIGNAL and result.signal_date.iloc[-1] == LAST_SIGNAL
    assert result.execution_date.iloc[0] == FIRST_OPEN and result.end_execution.iloc[-1] == LAST_OPEN
    assert result.end_execution.iloc[:-1].tolist() == result.execution_date.iloc[1:].tolist()
    return result


def build():
    old = source.old
    old.START, old.END = pd.Period("2022-12"), pd.Period("2025-12")
    source.FIRST_OPEN, source.LAST_OPEN = FIRST_OPEN, LAST_OPEN
    panel, days, ends, market = old.load_base()
    cal = calendar(days, ends)
    panel = panel.loc[panel.signal_date.isin(cal.signal_date)].reset_index(drop=True)
    panel = old.price_factors(old.financial_factors(panel), days, ends, market)
    panel["eligible"] = panel.is_st.eq(0) & panel.listed_days.ge(old.CFG["min_listing_days"]) & panel.signal_trade
    price, labels, marks = source.price_features(panel, days, ends, cal, source.bad_dates())
    panel = source.financial(panel.merge(price, on=source.KEY, validate="one_to_one"))
    for name, field in source.FACTORS.items():
        panel[name] = old.standardize(panel[field].where(panel.eligible & np.isfinite(panel[field])), panel.month)
    panel["split"] = "formal_historical_replay"
    target_check = panel[source.KEY + ["forward_1m"]].merge(labels, on=source.KEY, validate="one_to_one")
    np.testing.assert_allclose(target_check.forward_1m, target_check.close_return_1)
    first = pd.read_parquet(source.STAGING / "signal_panel.parquet")
    columns = [*source.KEY, "eligible", "sigma_60", "valid_returns_60", *source.NAMES]
    a = first.loc[first.signal_date.eq(FIRST_SIGNAL), columns].sort_values("code", ignore_index=True)
    b = panel.loc[panel.signal_date.eq(FIRST_SIGNAL), columns].sort_values("code", ignore_index=True)
    pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-10)
    assert not panel[source.KEY].duplicated().any() and panel.groupby("signal_date").size().eq(300).all()
    assert len(panel) == 10_500 and marks.date.max() == LAST_OPEN
    for col in [c for c in panel if c.endswith(("_pubDate", "_pub"))]:
        assert (panel[col].isna() | panel[col].lt(panel.signal_date)).all(), col
    source.csv(cal, OUTPUT/"rebalance_calendar.csv")
    panel.drop(columns=["forward_1m", "forward_1m_date"]).to_parquet(OUTPUT/"signal_panel.parquet", index=False)
    labels.to_parquet(OUTPUT/"return_labels.parquet", index=False)
    marks.to_parquet(OUTPUT/"execution_marks.parquet", index=False)
    print("10,500 formal stock-months and 35 open-to-open holds. December 2022 scores and risk inputs match the frozen panel.")


if __name__ == "__main__":
    build()

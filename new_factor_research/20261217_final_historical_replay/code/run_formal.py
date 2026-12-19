import sys
import pandas as pd
from build_formal import RUN, FIRST_OPEN, LAST_OPEN, FIRST_SIGNAL, OUTPUT, source

sys.path.insert(0, str(RUN.with_name("20261217_15factor_fixed_round2") / "code"))
import run_round2 as v2

KEY = source.KEY
SIGNAL_COLUMNS = [*KEY, "split", "eligible", "sigma_60", "valid_returns_60", *source.NAMES]
LABEL_COLUMNS = [*KEY, "close_date_1", "close_return_1"]


def load():
    warm = pd.read_parquet(source.STAGING/"signal_panel.parquet", columns=SIGNAL_COLUMNS)
    history = pd.read_parquet(source.STAGING/"return_labels.parquet", columns=LABEL_COLUMNS)
    formal = pd.read_parquet(OUTPUT/"signal_panel.parquet", columns=SIGNAL_COLUMNS)
    labels = pd.read_parquet(OUTPUT/"return_labels.parquet", columns=LABEL_COLUMNS)
    cal = pd.read_csv(OUTPUT/"rebalance_calendar.csv", parse_dates=["signal_date","execution_date","end_execution"])
    marks = pd.read_parquet(OUTPUT/"execution_marks.parquet")
    signal = pd.concat([warm.loc[warm.signal_date.lt(FIRST_SIGNAL)], formal], ignore_index=True)
    label = pd.concat([history.loc[history.signal_date.lt(FIRST_SIGNAL)], labels], ignore_index=True)
    source.END = LAST_OPEN
    ix = source.benchmark().loc[FIRST_OPEN:LAST_OPEN]
    assert not signal[KEY].duplicated().any() and not label[KEY].duplicated().any()
    pd.testing.assert_frame_equal(signal[KEY].sort_values(KEY, ignore_index=True),
                                  label[KEY].sort_values(KEY, ignore_index=True))
    assert len(cal) == 35 and cal.execution_date.min() == FIRST_OPEN and cal.end_execution.max() == LAST_OPEN
    assert labels.close_date_1.max() < LAST_OPEN and ix.index.min() == FIRST_OPEN and ix.index.max() == LAST_OPEN
    assert set(marks.code.unique()) == set(formal.code.unique())
    return signal, label, cal, marks, ix

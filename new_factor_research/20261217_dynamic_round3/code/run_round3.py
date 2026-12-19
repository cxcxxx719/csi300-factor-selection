import pandas as pd
from formation import RESULTS, form, v2
from inputs import NAMES, csv
from trading import run_book


def main():
    signal, labels, calendar, marks, index = v2.load()
    scores, states = form(signal, labels)
    market = v2.market(marks, index, signal)
    scores = scores.loc[scores.signal_date.isin(calendar.signal_date)].dropna(subset=NAMES)
    rows = []
    for name in ("C28", "D1", "D2", "D3", "D5-1", "D5-2"):
        model = name if name in ("D1", "D2") else "C28"
        book, *_ = run_book(model, scores, calendar, states, market,
                            buffer=name == "D3", exposure_rule=name if name.startswith("D5") else None)
        rows.append(dict(window="full", pool="all_15", strategy=name, position_weights="W0",
                         **v2.metrics(book, book.monthly)))
    csv(pd.DataFrame(rows), RESULTS / "performance_comparison.csv")


if __name__ == "__main__":
    main()

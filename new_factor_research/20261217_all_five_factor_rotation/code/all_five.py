from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
FORMAL = RUN.with_name("20261217_final_historical_replay")
sys.path.insert(0, str(FORMAL/"code"))
import run_formal as formal
from diagnostics import mean_test,monthly,pair_stats
from inputs import KEY,NAMES,csv

RESULTS = RUN/"results"
FACTORS = ["RMOM", "BP", "REV20", "CFQ", "CFOM"]
MODEL = "Independent-IC-All5"
NEUTRAL = 1/5
PERTURBATION = 1/12
VOTE_SCALE = PERTURBATION/(2*(len(FACTORS)-1)/len(FACTORS))


def marginal_evidence(signal, label):
    matched = signal[KEY+["H5",*NAMES]].merge(
        label[KEY+["close_date_1","close_return_1"]], on=KEY,validate="one_to_one"
    ).dropna(subset=[*NAMES,"close_return_1"])
    assert matched.groupby("signal_date").close_date_1.nunique().eq(1).all()
    realized = matched.groupby("signal_date").close_date_1.first()
    outputs = {}
    for factor in FACTORS:
        peers = [p for p in FACTORS if p != factor]
        bump = PERTURBATION*(matched[factor]-matched[peers].mean(axis=1))
        scored = matched.assign(up=matched.H5+bump,down=matched.H5-bump)
        a,b = monthly(scored,"up"),monthly(scored,"down")
        assert a.n.equals(b.n)
        outputs[factor] = pd.DataFrame(dict(
            realized=realized, up_ic=a.rank_ic, down_ic=b.rank_ic, stocks=a.n,
            relative_ic=a.rank_ic-b.rank_ic,
        )).dropna(subset="relative_ic").sort_index()
    csv(pd.concat([t.reset_index().assign(factor=f) for f,t in outputs.items()],
                  ignore_index=True),RESULTS/"marginal_rank_ic_history.csv")
    return outputs


def apply_weights(signal, histories):
    votes = np.zeros(len(FACTORS))
    applied = np.full(len(FACTORS),NEUTRAL)
    active = None
    records,used = [],[]
    for date in sorted(signal.signal_date.unique()):
        if date.month%3==0:
            active = date
            checks = [vote(histories[factor],date) for factor in FACTORS]
            votes = np.asarray([c[0] for c in checks])
            applied = NEUTRAL + VOTE_SCALE*(votes-votes.mean())
            info = [c[1] for c in checks]
            used.extend(c[2].reset_index().assign(factor=factor,decision_signal=date)
                        for factor,c in zip(FACTORS,checks))
        else:
            info = [dict(status="carry") for _ in FACTORS]
        records.extend(dict(signal_date=date,decision_signal=active,factor=f,weight=weight,
                            sign_vote=vote,**record)
                       for f,weight,vote,record in zip(FACTORS,applied,votes,info))
    weights = pd.DataFrame(records)
    training = pd.concat(used,ignore_index=True)
    assert training.realized.lt(training.decision_signal).all()
    np.testing.assert_allclose(weights.groupby("signal_date").weight.sum(),1.0)
    assert weights.weight.between(NEUTRAL-PERTURBATION-1e-10,NEUTRAL+PERTURBATION+1e-10).all()
    csv(weights,RESULTS/"factor_weights.csv")
    csv(training,RESULTS/"rolling_training_months.csv")
    matrix = weights.pivot(index="signal_date",columns="factor",values="weight").reindex(
        signal.signal_date
    )[FACTORS].to_numpy()
    scored = (signal[FACTORS].to_numpy()*matrix).sum(axis=1)
    signal[MODEL] = np.where(np.equal(matrix,NEUTRAL).all(axis=1),signal.H5,scored)
    return signal


def vote(history, date):
    sample = history.loc[history.realized.lt(date)].tail(12)
    pos = int(sample.relative_ic.gt(0).sum())
    neg = int(sample.relative_ic.lt(0).sum())
    avg = sample.relative_ic.mean()
    full = len(sample) == 12
    direction = int(full and pos >= 8 and avg > 0) - int(full and neg >= 8 and avg < 0)
    stats = dict(
        usable_months=len(sample), positive_votes=pos, negative_votes=neg,
        mean_relative_ic=avg, latest_label=sample.realized.max(),
        status="tilt" if direction else "neutral" if full else "history_insufficient",
    )
    return direction, stats, sample


def main():
    signal, labels, _, _, _ = formal.load()
    signal["H5"] = signal[["BP", "RMOM", "REV20", "CFQ", "CFOM"]].mean(axis=1, skipna=False)
    apply_weights(signal, marginal_evidence(signal, labels))


if __name__ == "__main__":
    main()

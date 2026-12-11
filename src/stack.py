"""Nested logistic stack on logit-ranks, with fold-local zero-fraud zones.

Every member is an out-of-fold (OOF) prediction made on the community folds
StratifiedKFold(5, shuffle=True, random_state=42). The stacker is scored on
different outer splits (seeds 7, 8, 9), and everything that sees labels
(stacker weights, zone cutoffs) is fit on the outer training rows only.
"""

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

C = 0.01
SEEDS = (7, 8, 9)
MIN_ROWS = 1000
ZONE_COLUMNS = (
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
    "distance_from_home_km", "card_age_months", "customer_age",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
    "prior_disputes", "cvv_retry_count",
)


def logit_rank(x):
    """Map a score vector to logit(rank / (n + 1)): scale-free and monotone."""
    x = np.asarray(x, dtype=float)
    return logit(rankdata(x) / (len(x) + 1))


def rank_matrix(columns):
    """Stack member vectors (float32, as stored) into a logit-rank matrix."""
    first = np.asarray(columns[0])
    matrix = np.empty((len(first), len(columns)))
    for j, values in enumerate(columns):
        matrix[:, j] = logit_rank(np.asarray(values).astype(np.float32, copy=True))
    return matrix


def learn_zones(features, y, min_rows=MIN_ROWS):
    """Tails of each column beyond the most extreme training fraud.

    A tail becomes a zone when it holds at least `min_rows` training rows and,
    by construction, no fraud at all.
    """
    fraud = features[y == 1]
    zones = []
    for column in ZONE_COLUMNS:
        low, high = fraud[column].min(), fraud[column].max()
        values = features[column]
        for tail, cutoff, mask in (("lower", low, values < low), ("upper", high, values > high)):
            if int(mask.sum()) >= min_rows:
                zones.append({"column": column, "tail": tail, "cutoff": float(cutoff),
                              "fit_rows": int(mask.sum())})
    return zones


def demote(margins, features, zones):
    """Move every row inside a zone below all other rows (order kept within the zone)."""
    flagged = np.zeros(len(margins), dtype=bool)
    for zone in zones:
        values = features[zone["column"]].to_numpy()
        flagged |= values < zone["cutoff"] if zone["tail"] == "lower" else values > zone["cutoff"]
    adjusted = margins.copy()
    if flagged.any():
        adjusted[flagged] -= max(100.0, margins[flagged].max() - margins.min() + 1.0)
    return adjusted, flagged


def nested_oof(X, features, y, widths, min_rows=MIN_ROWS, seeds=SEEDS):
    """Stack OOF for several nested member sets at once (the first `w` columns each).

    For each outer seed and fold: fit the logistic stacker and the zones on the
    outer training rows, predict the held-out rows. Seeds are combined by
    averaging ranks. Using column prefixes keeps a base and an extended stack
    on exactly the same splits, so their difference is a paired comparison.
    """
    oof = {w: np.zeros(len(y)) for w in widths}
    splits = []
    for seed in seeds:
        part = {w: np.empty(len(y)) for w in widths}
        for fold, (fit, valid) in enumerate(
                StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
            zones = learn_zones(features.iloc[fit], y[fit], min_rows)
            row = {"seed": seed, "fold": fold, "zones": len(zones)}
            for w in widths:
                model = LogisticRegression(C=C, max_iter=5000).fit(X[fit, :w], y[fit])
                part[w][valid], flagged = demote(
                    model.decision_function(X[valid, :w]), features.iloc[valid], zones)
                row[f"demoted_{w}"] = int(flagged.sum())
            splits.append(row)
        for w in widths:
            oof[w] += rankdata(part[w]) / len(seeds)
    return oof, splits


def fit_full(X, features, y, X_test, test_features, min_rows=MIN_ROWS):
    """Final model: stacker and zones fit on all training rows, applied to test."""
    model = LogisticRegression(C=C, max_iter=5000).fit(X, y)
    zones = learn_zones(features, y, min_rows)
    test_pred, flagged = demote(model.decision_function(X_test), test_features, zones)
    return test_pred, model.coef_[0], zones, int(flagged.sum())

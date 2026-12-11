"""Paired AUC comparison with the DeLong variance (fast form of Sun and Xu, 2014)."""

import numpy as np
from scipy.stats import norm, rankdata


def _components(score, pos, neg):
    m, n = pos.sum(), neg.sum()
    all_ranks = rankdata(score)
    auc = (all_ranks[pos].sum() / m - (m + 1) / 2) / n
    v01 = (all_ranks[pos] - rankdata(score[pos])) / n       # one value per positive
    v10 = 1 - (all_ranks[neg] - rankdata(score[neg])) / m   # one value per negative
    return auc, v01, v10


def auc(y, score):
    y = np.asarray(y).astype(bool)
    return _components(np.asarray(score, float), y, ~y)[0]


def paired_delta(y, a, b):
    """AUC(a) - AUC(b), nominal paired SE and two-sided p-value.

    Does not adjust for CV dependence or repeated model selection.
    """
    y = np.asarray(y).astype(bool)
    pos, neg = y, ~y
    auc_a, a01, a10 = _components(np.asarray(a, float), pos, neg)
    auc_b, b01, b10 = _components(np.asarray(b, float), pos, neg)
    var = np.var(a01 - b01, ddof=1) / pos.sum() + np.var(a10 - b10, ddof=1) / neg.sum()
    se = float(np.sqrt(max(var, 0.0)))
    delta = float(auc_a - auc_b)
    p = float(2 * norm.sf(abs(delta) / se)) if se > 0 else float(delta != 0)
    return {"delta": delta, "se": se, "p": p}

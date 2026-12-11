import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.stack import ZONE_COLUMNS, demote, learn_zones, logit_rank, nested_oof, rank_matrix
from src.stats import auc, paired_delta


def toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    features = pd.DataFrame({c: rng.normal(size=n) for c in ZONE_COLUMNS})
    signal = features["velocity_score"] + 0.5 * rng.normal(size=n)
    y = (signal > np.quantile(signal, 0.9)).astype(int)
    members = [signal + rng.normal(scale=s, size=n) for s in (0.5, 1.0, 2.0)]
    return features, y, members


class StatsTest(unittest.TestCase):
    def test_auc_matches_sklearn(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 500)
        s = y + rng.normal(size=500)
        self.assertAlmostEqual(auc(y, s), roc_auc_score(y, s), places=12)

    def test_delong_se_matches_bootstrap(self):
        # The analytical SE of a paired AUC difference should agree with a bootstrap.
        rng = np.random.default_rng(2)
        n = 3000
        y = rng.integers(0, 2, n)
        a = y + rng.normal(size=n)
        b = a + rng.normal(scale=0.7, size=n)
        se = paired_delta(y, a, b)["se"]
        boot = []
        for _ in range(400):
            i = rng.integers(0, n, n)
            boot.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
        self.assertAlmostEqual(se, np.std(boot), delta=0.15 * se)

    def test_identical_scores_have_zero_delta(self):
        y = np.r_[np.zeros(50), np.ones(50)]
        s = np.arange(100.0)
        self.assertEqual(paired_delta(y, s, s)["delta"], 0.0)


class StackTest(unittest.TestCase):
    def test_logit_rank_is_monotone_and_finite(self):
        x = np.array([3.0, -1.0, 10.0, 0.5])
        r = logit_rank(x)
        self.assertTrue(np.isfinite(r).all())
        self.assertTrue((np.argsort(r) == np.argsort(x)).all())

    def test_zones_contain_no_training_fraud(self):
        features, y, _ = toy()
        for zone in learn_zones(features, y, min_rows=50):
            values = features[zone["column"]]
            inside = values < zone["cutoff"] if zone["tail"] == "lower" else values > zone["cutoff"]
            self.assertEqual(int(y[inside.to_numpy()].sum()), 0)
            self.assertGreaterEqual(int(inside.sum()), 50)

    def test_demote_moves_zone_rows_to_the_bottom(self):
        features, y, members = toy()
        zones = [{"column": "customer_age", "tail": "lower", "cutoff": -1.0}]
        margins = np.asarray(members[0])
        adjusted, flagged = demote(margins, features, zones)
        self.assertTrue(flagged.any())
        self.assertLess(adjusted[flagged].max(), adjusted[~flagged].min())
        # order inside the zone is kept
        self.assertTrue((np.argsort(adjusted[flagged]) == np.argsort(margins[flagged])).all())

    def test_shuffled_labels_give_chance_auc(self):
        # Stacker sanity check: with fixed member scores and permuted labels, AUC should be about 0.5.
        features, y, members = toy()
        y_shuffled = y[np.random.default_rng(3).permutation(len(y))]
        X = rank_matrix(members)
        oof, _ = nested_oof(X, features, y_shuffled, widths=(3,), min_rows=50, seeds=(7,))
        self.assertLess(abs(auc(y_shuffled, oof[3]) - 0.5), 0.04)

    def test_stack_beats_its_weakest_member(self):
        features, y, members = toy()
        X = rank_matrix(members)
        oof, _ = nested_oof(X, features, y, widths=(1, 3), min_rows=50, seeds=(7,))
        self.assertGreater(auc(y, oof[3]), auc(y, members[2]))


if __name__ == "__main__":
    unittest.main()

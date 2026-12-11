"""My own member: shallow LightGBM on raw columns plus nested digit target encoding.

    python train_own_member.py     # about 25 minutes on 12 CPU threads

The recipe follows goodpjw2008's public "Part 3/5" notebook (3-leaf trees on
per-value and digit-key target encodings); I reimplemented it on the shared folds.
Every encoding is cross-fitted inside the training folds, and early stopping
uses a 10% split of the training folds, never the scored fold.
Writes members/exp001_lgb3_digitte/{oof,test}.npy.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.features import ID, TARGET, add_keys, te_fit_transform

SEEDS = (0, 1, 2)
PARAMS = dict(n_estimators=20000, learning_rate=0.03, num_leaves=3, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
              max_bin=255, n_jobs=12, verbose=-1)


def community_folds(y):
    folds = np.empty(len(y), dtype=np.int64)
    for k, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[valid] = k
    return folds


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = train.pop(TARGET)
    train.pop(ID)
    test.pop(ID)
    folds = community_folds(y)

    # Encoders see exact raw values and digit keys; the trees also get the raw columns.
    train_keys = pd.concat([train, add_keys(train)], axis=1)
    test_keys = pd.concat([test, add_keys(test)], axis=1)
    cols = train_keys.columns.tolist()
    raw_cols = train.columns.tolist() + [c for c in cols if c.startswith("cents_")]
    train_raw, test_raw = train_keys[raw_cols].copy(), test_keys[raw_cols].copy()
    for col in train.select_dtypes(include=["object", "str"]):
        dtype = pd.CategoricalDtype(pd.unique(pd.concat([train[col], test[col]]).dropna()))
        train_raw[col], test_raw[col] = train[col].astype(dtype), test[col].astype(dtype)
    for col in train.select_dtypes(include="bool"):
        train_raw[col], test_raw[col] = train[col].astype(np.int8), test[col].astype(np.int8)

    oof = np.zeros((len(SEEDS), len(y)))
    test_pred = np.zeros(len(test))
    for k in range(5):
        outer = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        fit_i, es_i = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=100 + k)
                           .split(outer, y.iloc[outer]))
        fit, es = outer[fit_i], outer[es_i]
        raws = [train_raw.iloc[fit], train_raw.iloc[es], train_raw.iloc[valid], test_raw]
        for s in SEEDS:
            fit_te, apply_te = te_fit_transform(
                train_keys.iloc[fit], y.iloc[fit],
                [train_keys.iloc[es], train_keys.iloc[valid], test_keys], cols, seed=s)
            x_fit, x_es, x_valid, x_test = [pd.concat([r, t], axis=1)
                                            for r, t in zip(raws, [fit_te, *apply_te])]
            model = lgb.LGBMClassifier(**PARAMS, random_state=42 + s)
            model.fit(x_fit, y.iloc[fit], eval_set=[(x_es, y.iloc[es])], eval_metric="auc",
                      callbacks=[lgb.early_stopping(300, verbose=False)])
            oof[s, valid] = model.predict_proba(x_valid)[:, 1]
            test_pred += model.predict_proba(x_test)[:, 1] / (5 * len(SEEDS))
        print(f"fold {k}: AUC {roc_auc_score(y.iloc[valid], oof[:, valid].mean(0)):.5f}", flush=True)

    out = Path("members/exp001_lgb3_digitte")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof.mean(0))
    np.save(out / "test.npy", test_pred)
    print(f"OOF AUC {roc_auc_score(y, oof.mean(0)):.5f} (original run: 0.95028)")


if __name__ == "__main__":
    main()

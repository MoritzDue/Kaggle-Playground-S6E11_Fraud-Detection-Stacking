"""Digit keys and cross-fitted m-estimate encodings for tabular models."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
ID = "id"
FLOATS6 = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
_POWERS_OF_TEN = np.array([10**i for i in range(19)], dtype=np.int64)


def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Return the six integer keys per float column, in input row order."""
    keys = {}
    for col in FLOATS6:
        x = df[col].to_numpy(dtype=float)
        integer = np.floor(x).astype(np.int64)
        magnitude = np.abs(integer)
        length = np.searchsorted(_POWERS_OF_TEN, magnitude, side="right").clip(min=1)
        first = magnitude // _POWERS_OF_TEN[length - 1]
        first_two = magnitude // _POWERS_OF_TEN[(length - 2).clip(min=0)]
        negative = 1_000_000 * (x < 0)
        keys[f"cents_{col}"] = np.rint(x * 100).astype(np.int64) % 100
        keys[f"key_int_{col}"] = integer
        keys[f"key_ten_{col}"] = np.floor(x / 10).astype(np.int64)
        keys[f"key_dec_{col}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
        keys[f"key_l1_{col}"] = length * 10 + first + negative
        keys[f"key_l2_{col}"] = length * 100 + first_two + negative
    return pd.DataFrame(keys, index=df.index, copy=False)


def te_fit_transform(
    train_keys_df, y_train, apply_dfs, cols, smooth=20.0, inner=5, seed=0,
    *, fold_local_prior=False,
):
    """Return (cross-fitted training frame, list of encoded application frames)."""
    y = np.asarray(y_train, dtype=np.float64)
    prior = y.mean()
    frames = [train_keys_df, *apply_dfs]
    boundaries = np.cumsum([len(frame) for frame in frames])
    encoded = [{} for frame in frames]
    splitter = StratifiedKFold(n_splits=inner, shuffle=True, random_state=seed)
    held_out = [valid for _, valid in splitter.split(y, y)]
    held_out_labels = [y[valid] for valid in held_out]
    inner_priors = [
        (y.sum() - labels.sum()) / (len(y) - len(labels))
        if fold_local_prior else prior
        for labels in held_out_labels
    ]

    for col in cols:
        values = pd.concat([frame[col] for frame in frames], ignore_index=True)
        codes, unique = pd.factorize(values, use_na_sentinel=False)
        n_values = len(unique)
        train_codes = codes[:len(y)]
        counts = np.bincount(train_codes, minlength=n_values)
        sums = np.bincount(train_codes, weights=y, minlength=n_values)
        name = f"te_{col}"
        train_encoded = np.empty(len(y), dtype=np.float32)
        for valid, labels, inner_prior in zip(held_out, held_out_labels, inner_priors):
            valid_codes = train_codes[valid]
            fit_counts = counts - np.bincount(valid_codes, minlength=n_values)
            fit_sums = sums - np.bincount(valid_codes, weights=labels, minlength=n_values)
            # A zero count is unseen even when smoothing is disabled.
            numerator = fit_sums[valid_codes] + smooth * inner_prior
            denominator = fit_counts[valid_codes] + smooth
            train_encoded[valid] = np.divide(
                numerator, denominator, out=np.full(len(valid), inner_prior),
                where=fit_counts[valid_codes] > 0,
            )
        encoded[0][name] = train_encoded

        rates = np.divide(
            sums + smooth * prior, counts + smooth,
            out=np.full(n_values, prior), where=counts > 0,
        ).astype(np.float32)
        for result, start, stop in zip(encoded[1:], boundaries[:-1], boundaries[1:]):
            result[name] = rates[codes[start:stop]]

    result = [
        pd.DataFrame(columns, index=frame.index, copy=False)
        for columns, frame in zip(encoded, frames)
    ]
    return result[0], result[1:]

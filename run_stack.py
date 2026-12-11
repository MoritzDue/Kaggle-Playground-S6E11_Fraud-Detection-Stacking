"""Rebuild the final stacks: exp013 (142 members) and exp029 (155 members).

    python run_stack.py                  # about 6 minutes on 12 threads, ~2.3 GB RAM
    python run_stack.py --shuffle-labels # stacker shuffle check: CV should be about 0.5

Needs data/{train,test,sample_submission}.csv and members/<name>/{oof,test}.npy
(python fetch_members.py, plus python train_own_member.py for my own LightGBM).
Writes results/stack_check.json and submissions/{exp013,exp029}.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.stack import ZONE_COLUMNS, fit_full, nested_oof, rank_matrix
from src.stats import auc, paired_delta

# CVs of the original runs; the rebuild must match them.
EXPECTED = {"exp013": 0.9523910058944305, "exp029": 0.9525377893853626}
SHUFFLE_SEED = 20261119


def load(names, folder, filename, size):
    columns = []
    for name in names:
        values = np.load(Path(folder) / name / filename, mmap_mode="r")
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"{name}/{filename}: expected {size} finite values")
        columns.append(values)
    return columns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--members", default="members")
    ap.add_argument("--shuffle-labels", action="store_true")
    args = ap.parse_args()

    table = pd.read_csv("members.csv")
    names = table["member"].tolist()
    n_base = int((~table["added_in_exp029"]).sum())
    assert not table["added_in_exp029"].iloc[:n_base].any(), "base members must come first"

    train = pd.read_csv(Path(args.data) / "train.csv", usecols=[*ZONE_COLUMNS, "is_fraud"])
    y = train.pop("is_fraud").to_numpy()
    if args.shuffle_labels:
        y = y[np.random.default_rng(SHUFFLE_SEED).permutation(len(y))]
    test = pd.read_csv(Path(args.data) / "test.csv", usecols=["id", *ZONE_COLUMNS])
    submission = pd.read_csv(Path(args.data) / "sample_submission.csv")
    assert test.pop("id").equals(submission["id"])

    X = rank_matrix(load(names, args.members, "oof.npy", len(y)))
    oof, splits = nested_oof(X, train, y, widths=(n_base, len(names)))
    base, final = oof[n_base], oof[len(names)]

    report = {
        "shuffled_labels": args.shuffle_labels,
        "members": {"exp013": n_base, "exp029": len(names)},
        "cv": {"exp013": float(auc(y, base)), "exp029": float(auc(y, final))},
        "exp029_vs_exp013": paired_delta(y, final, base),
        "splits": splits,
    }
    if not args.shuffle_labels:
        for key, value in EXPECTED.items():
            report.setdefault("matches_original", {})[key] = bool(abs(report["cv"][key] - value) < 1e-9)
        X_test = rank_matrix(load(names, args.members, "test.npy", len(submission)))
        out = Path("submissions")
        out.mkdir(exist_ok=True)
        for key, width in (("exp013", n_base), ("exp029", len(names))):
            pred, coef, zones, demoted = fit_full(X[:, :width], train, y, X_test[:, :width], test)
            submission["is_fraud"] = rankdata(pred) / (len(submission) + 1)
            submission.to_csv(out / f"{key}.csv", index=False)
            report[f"{key}_test"] = {"zones": zones, "demoted_rows": demoted}
            if key == "exp029":
                report["weights"] = dict(zip(names, map(float, coef)))
    Path("results").mkdir(exist_ok=True)
    name = "stack_check_shuffled.json" if args.shuffle_labels else "stack_check.json"
    Path("results", name).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("cv", "exp029_vs_exp013")}, indent=1))
    if "matches_original" in report:
        print("matches original runs:", report["matches_original"])


if __name__ == "__main__":
    main()

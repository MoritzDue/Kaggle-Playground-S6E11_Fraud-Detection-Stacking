"""Download the 154 public members listed in members.csv from Kaggle.

    pip install kaggle   # and put your API token in ~/.kaggle/kaggle.json
    python fetch_members.py

Each dataset is downloaded once to raw/<owner>__<slug>/, then every member is
extracted to members/<member>/{oof,test}.npy (float32, in train.csv / test.csv
row order) and checked against the SHA-256 of the values I used. A mismatch means the
author has published a new version of the dataset since then.
"""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def load(path, column, ids):
    """1-D .npy, a column of a 2-D .npy, or a CSV/parquet column aligned by id."""
    path = Path(path)
    if path.suffix == ".npy":
        a = np.load(path, allow_pickle=False)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        if a.ndim == 2:
            a = a[:, int(column)]
        return a.astype(float).ravel()
    t = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    column = column or [c for c in t.columns if c not in ("id", "fold")][-1]
    if "id" in t.columns:
        t = t.drop_duplicates("id").set_index("id").reindex(ids)
        if t[column].isna().any():
            raise ValueError(f"{path}: {int(t[column].isna().sum())} ids missing")
    return t[column].to_numpy(dtype=float)


def find(folder, name):
    hits = sorted(p for p in Path(folder).rglob(Path(name).name) if p.is_file())
    if not hits:
        raise FileNotFoundError(f"{name} not in {folder}")
    return hits[0]


def main():
    table = pd.read_csv("members.csv", keep_default_na=False)
    table = table[table["oof_file"] != ""]            # my own member is trained, not downloaded
    train_ids = pd.read_csv("data/train.csv", usecols=["id"])["id"].to_numpy()
    test_ids = pd.read_csv("data/test.csv", usecols=["id"])["id"].to_numpy()
    changed = []
    for dataset, rows in table.groupby("dataset", sort=False):
        raw = Path("raw") / dataset.replace("/", "__")
        if not raw.exists():
            raw.mkdir(parents=True)
            subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", str(raw), "--unzip"],
                           check=True)
        for r in rows.itertuples():
            out = Path("members") / r.member
            out.mkdir(parents=True, exist_ok=True)
            for kind, file, column, ids, digest in (
                    ("oof", r.oof_file, r.oof_col, train_ids, r.oof_f32_sha256),
                    ("test", r.test_file, r.test_col, test_ids, r.test_f32_sha256)):
                values = load(find(raw, file), column, ids).astype("<f4")   # the stack ranks float32
                np.save(out / f"{kind}.npy", values)
                if hashlib.sha256(values.tobytes()).hexdigest() != digest:
                    changed.append(f"{r.member}/{kind}")
        print(f"{dataset}: {len(rows)} members")
    print(f"{len(table)} members written to members/")
    if changed:
        print(f"WARNING: {len(changed)} files differ from the versions I used "
              f"(newer dataset versions?), e.g. {changed[:5]}")


if __name__ == "__main__":
    main()

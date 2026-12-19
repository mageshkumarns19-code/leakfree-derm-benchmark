"""How much does an image-level split of HAM10000 leak?

Draws class-stratified image-level 85/15 splits and counts the test images whose
lesion (lesion_id in HAM10000_metadata.csv) also appears in the training part.

usage:  python scripts/leakage_audit.py path/to/HAM10000_metadata.csv [n_splits]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

meta = pd.read_csv(sys.argv[1])
n_splits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
classes = sorted(meta["dx"].unique())

counts = meta["lesion_id"].value_counts()
print(f"{len(meta)} images, {meta['lesion_id'].nunique()} lesions; "
      f"{(counts > 1).sum()} lesions have >1 image ({counts[counts > 1].sum()} images)")

rows = []
for seed in range(n_splits):
    train, test = train_test_split(meta, test_size=0.15, stratify=meta["dx"], random_state=seed)
    hit = test["lesion_id"].isin(set(train["lesion_id"]))
    rows.append([hit.mean()] + [hit[test["dx"] == c].mean() for c in classes])
r = 100 * np.array(rows)
out = pd.DataFrame({"mean_%": r.mean(0), "sd_%": r.std(0)}, index=["all"] + classes).round(1)
print(f"\nTest images whose lesion is also in training ({n_splits} image-level 85/15 splits):")
print(out.to_string())

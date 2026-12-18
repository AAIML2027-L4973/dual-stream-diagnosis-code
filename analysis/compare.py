"""Compare recomputed statistics with the saved ones.

Usage: python compare.py <output dir> <expected dir> [file names]
Without file names, the five tables of the main analysis are compared.
"""
import os
import sys

import numpy as np
import pandas as pd

OUT, EXP = sys.argv[1], sys.argv[2]
failed = False
NAMES = sys.argv[3:] or ['model_auc.csv', 'paired_tests.csv', 'gate_model_auc.csv', 'gate_paired_tests.csv', 'gate_seed_auc.csv']
for name in NAMES:
    a, b = pd.read_csv(os.path.join(OUT, name)), pd.read_csv(os.path.join(EXP, name))
    same = list(a.columns) == list(b.columns) and len(a) == len(b)
    worst = 0.0
    if same:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and a[c].dtype != bool:
                same &= bool((a[c].isna() == b[c].isna()).all())
                worst = max(worst, float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)), initial=0.0)))
            else:
                same &= bool((a[c].fillna('').astype(str) == b[c].fillna('').astype(str)).all())
    ok = same and worst < 1e-6
    failed |= not ok
    print(f'{name:24s} rows {len(a):4d}  largest difference {worst:.2e}  {"MATCH" if ok else "DIFFERENT"}')
sys.exit(1 if failed else 0)

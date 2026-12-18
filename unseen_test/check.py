"""Check 2 of the analysis plan: new-GPU scores of the paper's FF-C23 test videos against the saved ones."""
import glob, json, re, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
def auc(y, s):
    n1 = y.sum(); n0 = len(y) - n1; return (rankdata(s)[y == 1].sum() - n1*(n1+1)/2)/(n1*n0)
new = pd.concat([pd.read_parquet(f) for f in glob.glob(sys.argv[1] + '/*.parquet')]); ref = pd.read_parquet(sys.argv[2])
m = new.merge(ref, on=['run_id', 'video_id'], validate='1:1'); ok = len(m) == len(ref) == 9*280
m['family'] = m.run_id.str.replace(r'_fixed_no_bo_s\d_v002', '', regex=True)
for f, g in m.groupby('family'):
    e = g.groupby('video_id')[['video_logit', 'saved_logit', 'label']].mean(); y = e.label.to_numpy().astype(int)
    a, b = auc(y, e.video_logit), auc(y, e.saved_logit); rho = min(spearmanr(x.video_logit, x.saved_logit)[0] for _, x in g.groupby('run_id'))
    good = abs(a - b) <= .0005 and rho >= .999; ok &= good
    print(json.dumps(dict(model=f, auc_new=round(a, 6), auc_saved=round(b, 6), lowest_rank_correlation=round(float(rho), 6),
                          largest_logit_difference=round(float((g.video_logit-g.saved_logit).abs().max()), 5), passed=bool(good))))
sys.exit(0 if ok else 1)

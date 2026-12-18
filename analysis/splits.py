import sys, glob, os, pandas as pd
for d in sorted(glob.glob(os.path.join(sys.argv[1], '*'))):
    for f in sorted(glob.glob(os.path.join(d, '*.parquet'))):
        df = pd.read_parquet(f)
        cols = list(df.columns)
        pc = next((c for c in cols if c in ('partition', 'split')), None); lc = next((c for c in cols if c in ('label', 'binary_label', 'class')), None)
        print('==', os.path.basename(d), os.path.basename(f), df.shape, cols[:14])
        if pc and lc:
            sub = df[df.primary_include] if 'primary_include' in df else df
            print(sub.groupby([pc, lc]).size().unstack(fill_value=0).to_string())

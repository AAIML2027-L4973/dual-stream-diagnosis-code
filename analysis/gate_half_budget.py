"""Section VI, "Why they stay closed": state of the gates and of the training loss when half
of a run's summed learning rate has been spent, for the 12 fixed-recipe SwinFusion++ runs.

Usage: python gate_half_budget.py <original training_runs dir>
Reads gate_trajectories.csv (from gate_budget.py) and the per-epoch training logs.
"""
import glob, json, os, sys
import pandas as pd

RUNS = sys.argv[1]
T = pd.read_csv('gate_trajectories.csv')
rows = []
for run in sorted(r for r in T.run.unique() if r.startswith('principal_swinfusionpp') and 'fixed_no_bo' in r):
    t = T[T.run == run].sort_values('epoch'); last = t.iloc[-1]
    half = t[t.travel_budget >= 0.5 * last.travel_budget].iloc[0]
    bce = {}
    for f in glob.glob(os.path.join(RUNS, run, '**', 'training_*.json'), recursive=True):
        d = json.load(open(f)); bce[int(d['epoch'])] = d['training_bce']
    rows.append(dict(run=run, epochs=int(last.epoch), half_budget_epoch=int(half.epoch),
                     ffn_share_of_final=half.ffn_mean / last.ffn_mean,
                     bce_first=bce[min(bce)], bce_at_half=bce[int(half.epoch)], bce_last=bce[max(bce)]))
D = pd.DataFrame(rows)
print(D.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print(f'\nruns: {len(D)}; half-budget epoch {D.half_budget_epoch.min()} to {D.half_budget_epoch.max()}')
print(f'feed-forward gates at half budget: {100*D.ffn_share_of_final.min():.0f}% to {100*D.ffn_share_of_final.max():.0f}% of final size')
print(f'training loss: first epoch median {D.bce_first.median():.3f}; at half budget median {D.bce_at_half.median():.3f}; last epoch median {D.bce_last.median():.4f}')

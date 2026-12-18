# Code and per-video predictions

Anonymous material for the paper "Where Does the Generalization Gain Come From? Diagnosing
Cross-Attention in a Dual-Stream Deepfake Detector".

## Recompute the paper's statistics

No GPU and no videos are needed. It takes about 30 minutes on a laptop. With Python 3.12, in a
terminal:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
./reproduce.sh
```

The first two lines create a separate Python environment in this folder, so that the packages do not
touch the system Python. The package versions are pinned for Python 3.12. `reproduce.sh` is a Bash
script and was tested on Linux; on Windows, use WSL.

The script rebuilds the three-seed ensembles from the saved predictions, recomputes ROC-AUC, the
cluster bootstrap intervals, the rank-based cluster permutation tests, and the Holm adjustment, and
compares the results with the saved tables. Every table should print `MATCH`. It then writes the
table rows and the figure data to `output/tables` and `output/figures`. The last three steps do the
same for the test on manipulation types unseen in training.

## Contents

| Folder | Contents |
|---|---|
| `src/swinfusionpp/` | Encoders, stage taps, gated exchange, agreement readout, controls, data pipeline, training engine |
| `scripts/` | Data loading, face pipeline, training, tuning, and evaluation scripts |
| `gate_analysis/` | The open-gate variants, the removal of the exchange at test time, and their CPU tests |
| `configs/` | Model definitions (`models/`), the base recipe (`training/fixed_no_bo/`), the tuned settings (`training/bo_selected_v020_frozen/`), and the configuration of every run (`principal_runs/`, `gate_runs/`) |
| `splits/` | Train, validation, and test partitions with dependency clusters |
| `predictions/principal/` | Per-video scores of the fixed-recipe models, the tuned models, and the controls (three seeds) |
| `predictions/gate/` | Per-video scores of the gate-analysis runs; `__knockout` marks scores with the exchange removed |
| `analysis/` | Statistics, tables, and gate summaries |
| `expected/` | The values used in the paper |
| `unseen_test/` | The test on unseen manipulation types: analysis plan, scripts, per-video scores, result tables |

The folder names are the ones the code imports (`scripts`, `src/swinfusionpp`).

## The test on unseen manipulation types

| File | Contents |
|---|---|
| `ANALYSIS_PLAN.md` | The plan, written before any new video was scored, with its dated change log. It is reproduced word for word |
| `ANALYSIS_PLAN.sha256` | The hash of the plan after each change, with the time (UTC). The authors kept this record themselves; it is not an external timestamp |
| `new_videos.json` | The 560 fake videos, as FaceForensics++ paths. The 140 real videos are the FF-C23 test reals in `splits/ffpp_deepfakes_hq/` |
| `prepare_faces.py` | Face crops for new videos, made with the pipeline of the paper |
| `score.py` | Scores saved checkpoints on the face crops (seven clips per video, mean logit) |
| `check.py`, `reference_ffc23_logits.parquet` | The reproduction check: the FF-C23 test set scored again against the saved scores |
| `unseen_stats.py` | The statistics of the plan |
| `make_unseen_table.py` | Writes the rows of the table in the paper from the result tables |
| `scores/` | One file per checkpoint (57): the logit of each of the 700 videos |
| `results/stage1/` | Result tables of the first run, on the 42 checkpoints of groups 1 and 2 |
| `results/stage1_all/` | Result tables on all 57 checkpoints. The rows shared with `stage1/` are identical |

## Names

| In the files | In the paper |
|---|---|
| `ffpp_c23`, `ffpp_c40`, `celeb_df_v2`, `deeperforensics_1_0` | FF-C23, FF-C40, CDF, DFo |
| `fixed_no_bo`, `dataset_specific_bo` | fixed recipe, tuned |
| `sf`, `swin`, `vswin`, `late` | SwinFusion++, Swin-B, Video Swin-B, late fusion |
| `topology_control`, `capacity_control` | topology control, capacity control |
| `gate_lr30`, `gate_open` | 30x variant, open variant |
| `s1`, `s2`, `s3` | seeds 260901, 260902, 260903 |
| `sf_vs_topology`, `topology_vs_encoders`, `open_gates_vs_topology`, `per_type` | comparison families of the unseen-type test |

## Checks made on this folder

- `./reproduce.sh` prints `MATCH` for every table.
- Every Python file compiles, and the modules under `src/swinfusionpp` and the face-pipeline modules import
  (`swinfusionpp.training.hpo` needs `optuna`, listed in `requirements-training.txt`).
- The CPU tests in `gate_analysis/test_gate_variants.py` pass.

## Limits

- The datasets are not included. Request FaceForensics++, Celeb-DF v2, and DeeperForensics-1.0 from
  their owners. The folder holds no video and no face image.
- Model weights are not included because of their size (0.7 to 2.2 GB per checkpoint). `score.py`
  therefore cannot be run from this folder alone; its outputs are in `unseen_test/scores/`.
- The pretrained encoders are the torchvision files `swin_b-68c6b09e.pth` and
  `swin3d_b_1k-24f7c7c6.pth`. The code expects each next to its manifest under `artifacts/pretrained/`.
- The training and face-pipeline scripts are the ones used for the paper. They expect a preprocessed
  cache and bookkeeping files of the original runs (under `artifacts/` and `reports/`), which are not
  included, so training from scratch needs adaptation.
- `docs/decisions/decision_registry.yaml` is trimmed to the one entry the code reads.
- `gate_summary.py`, `gate_budget.py`, `gate_half_budget.py`, and `gate_new_runs.py` read the full
  training logs, which are not included; their outputs are in `expected/`.

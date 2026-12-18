#!/usr/bin/env bash
# Recomputes the paper's statistics from the saved per-video predictions and compares them with the saved tables.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p output/tables output/figures output/unseen
python analysis/paper_stats.py predictions/principal splits output > output/paper_stats.txt
python analysis/gate_stats.py predictions/principal predictions/gate output > output/gate_stats.txt
python analysis/compare.py output expected
python analysis/make_tables.py output output
# Test on manipulation types unseen in training (Section VII of the paper)
python unseen_test/unseen_stats.py unseen_test/scores output/unseen > output/unseen_stats.txt
python analysis/compare.py output/unseen unseen_test/results/stage1_all unseen_model_auc.csv unseen_paired_tests.csv unseen_seed_auc.csv
python unseen_test/make_unseen_table.py output/unseen output/tables > /dev/null
echo "Table rows and figure data are in output/tables and output/figures"

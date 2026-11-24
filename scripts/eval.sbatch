#!/bin/bash
# Llama eval on PACE ICE. Submit from the repo root; extra args go to src/eval.py.
#   smoke test:  sbatch scripts/eval.sbatch --limit 5 --n 2 --bs 4
#   full run:    sbatch -t 8:00:00 scripts/eval.sbatch --n 10
# ICE: no -A, no -p (partition is auto-routed). Results -> <repo>/results/, log -> <repo>/logs/.
#SBATCH -J llama-eval
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR/src"
echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo '+dirty')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/home/hice1/azhou314/.conda/envs/collapse/bin/python eval.py "$@"

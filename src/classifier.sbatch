#!/bin/bash
# Build the learned selector (run once, before any learned / soft run). Submit from src/:
#   sbatch classifier.sbatch
# 1. Model 0 samples 5 solutions per Set A problem, labeled by their tests (pools/setA/gen0_setA.jsonl)
# 2. CodeBERT is trained on them and frozen (classifier/, metrics in results/classifier/metrics.json)
# Then: sbatch run_loop.sbatch --strategy learned --cumulative --rounds 10
#       sbatch run_loop.sbatch --strategy soft --cumulative --rounds 10
#SBATCH -J collapse-classifier
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -t 2:00:00
#SBATCH -o logs/%x-%j.out

set -eo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$HOME/scratch/envs/collapse-vllm}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$SLURM_SUBMIT_DIR"
mkdir -p data
[ -f data/split.json ] || python make_split.py
python make_pool.py --set A --run setA --gen 0 --n 5 --seed 0
python train_classifier.py --pool pools/setA/gen0_setA.jsonl --out classifier "$@"

#!/bin/bash
# Diversity + exec filter and its random control with the new pool settings: 10 samples per
# problem at temperature 1.1 for the training pools. Eval keeps the old settings (5 samples,
# temperature 0.8) so held-out numbers compare with every earlier run. Submit from src/:
#   sbatch diverse_exec_n10_t11.sbatch
# Resubmitting continues where the last job stopped.
#SBATCH -J divexec-n10-t11
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1   # keep every run on the same GPU type
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out

set -eo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$HOME/scratch/envs/collapse-vllm}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p data
[ -f data/split.json ] || python make_split.py

# training pools: n=10, T=1.1. --skip_eval because eval runs below with the old settings
GEN_TEMP=1.1 python run_loop.py --rounds 10 --n 10 --cumulative --low_mem --skip_eval \
    --strategy diverse_exec --m 2 --run divexec2_n10_t11
GEN_TEMP=1.1 python run_loop.py --rounds 10 --n 10 --cumulative --low_mem --skip_eval \
    --strategy random --match divexec2_n10_t11 --match_by problem --run rand-divexec2_n10_t11

# eval: n=5, T=0.8, the same as all earlier runs
for R in divexec2_n10_t11 rand-divexec2_n10_t11; do
    GEN_TEMP=0.8 python eval.py --run $R --n 5
done

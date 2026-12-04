#!/bin/bash
# Recursive self-training loop on Set B (see run_loop.py). Submit from src/:
#   sbatch run_loop.sbatch                          # 5 rounds, 5 samples/problem, no selection
#   sbatch run_loop.sbatch --strategy exec          # any run_loop.py flags pass through
#   sbatch run_loop.sbatch --strategy random        # random subset, as many samples as the exec run
#                                                   # trained on each round (run exec first)
#   sbatch run_loop.sbatch --strategy random --match exec --match_by problem   # ... per problem
#   (--match takes any finished run in adapters/, e.g. --match exec_cumulative)
#   sbatch run_loop.sbatch --strategy random --keep_frac 0.5   # random half of every pool
#   sbatch run_loop.sbatch --strategy diverse_exec --m 2   # passing, duplicates dropped, 2 most different
#   sbatch run_loop.sbatch --cumulative             # keep LoRA weights between generations
#   sbatch run_loop.sbatch --run smoke --rounds 1 --limit 10   # quick end-to-end test
#   CONDA_ENV=collapse-vllm sbatch run_loop.sbatch  # if your vLLM env lives somewhere else
# Resubmitting the same command resumes where the last job stopped.
#SBATCH -J collapse-loop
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
export VLLM_WORKER_MULTIPROC_METHOD=spawn   # fork crashes: CUDA is already initialized in the parent

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p data
[ -f data/split.json ] || python make_split.py   # seed 42, so everyone gets the same split
python run_loop.py "$@"

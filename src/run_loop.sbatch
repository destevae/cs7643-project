#!/bin/bash
# Recursive self-training loop on Set B (see run_loop.py). Submit from src/:
#   sbatch run_loop.sbatch                          # 5 rounds, 5 samples/problem, no selection
#   sbatch run_loop.sbatch --strategy exec          # any run_loop.py flags pass through
#   CONDA_ENV=collapse-vllm sbatch run_loop.sbatch  # if your vLLM env lives somewhere else
# Resubmitting the same command resumes where the last job stopped.
# Needs src/logs/ to exist (mkdir -p logs), or Slurm silently drops the log.
#SBATCH -J collapse-loop
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1          # TODO: set the Blackwell type, e.g. gpu:<NAME>:1 (find it with: sinfo -o "%G" | sort -u)
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out

set -eo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$HOME/scratch/envs/collapse-vllm}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python run_loop.py "$@"

#!/bin/bash
# Held-out eval of a run's generations (see eval.py). run_loop.py already calls this at the end;
# use this to eval on its own while or after a loop runs. Submit from src/:
#   sbatch eval.sbatch --run none
#   sbatch eval.sbatch --run none --gens 0 3
# Don't run two evals of the same --run at once: they would append to the same files.
#SBATCH -J collapse-eval
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1   # same GPU type as the loop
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
python eval.py "$@"

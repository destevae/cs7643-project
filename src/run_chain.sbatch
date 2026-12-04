#!/bin/bash
#SBATCH -J collapse-chain
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out

set -eo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-collapse-vllm}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p data
[ -f data/split.json ] || python make_split.py

python run_loop.py --rounds 10 --cumulative --skip_eval --strategy diverse --m 2 --run div2_n10_t11
python run_loop.py --rounds 10 --cumulative --skip_eval --strategy random --match div2_n10_t11 --match_by problem --run rand2_n10_t11
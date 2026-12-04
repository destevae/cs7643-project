=#!/bin/bash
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

# training pools: n=10, T=1.1 (defaults). --skip_eval because eval is run explicitly below.
python run_loop.py --rounds 10 --cumulative --skip_eval --strategy diverse --m 2 --run div2_n10_t11
python run_loop.py --rounds 10 --cumulative --skip_eval --strategy random --match div2_n10_t11 --match_by problem --run rand2_n10_t11

# eval, old settings (n=5, T=0.8): comparable with all earlier runs
for R in div2_n10_t11 rand2_n10_t11; do
  GEN_TEMP=0.8 EVAL_TAG=_old python eval.py --run $R --n 5
done

# eval, new settings (n=10, T=1.1)
for R in div2_n10_t11 rand2_n10_t11; do
  GEN_TEMP=1.1 EVAL_TAG=_new python eval.py --run $R --n 10
done
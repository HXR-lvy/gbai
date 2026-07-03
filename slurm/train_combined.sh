#!/bin/bash
#SBATCH --job-name=signllm-combined
#SBATCH --partition=q-multi-tenant-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/glabaio3/glabaio3user01/logs/signllm_combined_%j.out
#SBATCH --error=/home/glabaio3/glabaio3user01/logs/signllm_combined_%j.err

set -euo pipefail

module purge
module load slurm
module load cuda12.4/toolkit/12.4.1

source /home/glabaio3/glabaio3user01/miniconda3/etc/profile.d/conda.sh
conda activate signllm

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "HOST=$(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
which python && python --version && nvidia-smi

cd /home/glabaio3/glabaio3user01/muti_LP_test/gbai

python train_signllm.py --mode combined \
  --combined_data "GSL:data/gsl,CSL:data/csl" \
  --frame_dim 385 \
  --epochs 50 \
  --batch_size 8 \
  --d_model 512 \
  --out_dir outputs/combined

echo "Training complete."

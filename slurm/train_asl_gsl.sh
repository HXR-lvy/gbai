#!/bin/bash
#SBATCH --job-name=signllm-asl-gsl
#SBATCH --partition=q-multi-tenant-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=/home/glabaio3/glabaio3user01/logs/signllm_asl_gsl_%j.out
#SBATCH --error=/home/glabaio3/glabaio3user01/logs/signllm_asl_gsl_%j.err

set -euo pipefail

module purge
module load slurm
module load cuda12.4/toolkit/12.4.1

source /home/glabaio3/glabaio3user01/miniconda3/etc/profile.d/conda.sh
conda activate signllm

export TMPDIR="$HOME/tmp_pip"
mkdir -p "$TMPDIR"

echo "HOST=$(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
which python && python --version && nvidia-smi

cd /home/glabaio3/glabaio3user01/muti_LP_test/gbai

python train_asl_gsl.py \
  --asl_data data/asl \
  --gsl_data data/gsl \
  --epochs 50 \
  --batch_size 8 \
  --d_model 512 \
  --out_dir outputs/asl_gsl

echo "Training complete."
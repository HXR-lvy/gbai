#!/bin/bash
#SBATCH --job-name=signllm-infer
#SBATCH --partition=q-multi-tenant-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/glabaio3/glabaio3user01/logs/signllm_infer_%j.out
#SBATCH --error=/home/glabaio3/glabaio3user01/logs/signllm_infer_%j.err

set -euo pipefail

module purge
module load slurm
module load cuda12.4/toolkit/12.4.1

source /home/glabaio3/glabaio3user01/miniconda3/etc/profile.d/conda.sh
conda activate signllm

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "HOST=$(hostname)"

cd /home/glabaio3/glabaio3user01/muti_LP_test/gbai

# GSL inference
python infer_signllm.py \
  --text "und nun die wettervorhersage fuer morgen" \
  --ckpt outputs/gsl/best.pt \
  --gif outputs/gsl/demo.gif

# CSL inference
python infer_signllm.py \
  --text "鍥烘厠" \
  --ckpt outputs/csl/best.pt \
  --gif outputs/csl/demo.gif

# Render skeleton animations
python scripts/render_skeleton.py \
  --pose outputs/gsl/pred.npy \
  --out outputs/gsl/skeleton.mp4 --fps 25

python scripts/render_skeleton.py \
  --pose outputs/csl/pred.npy \
  --out outputs/csl/skeleton.mp4 --fps 25

echo "Inference complete."

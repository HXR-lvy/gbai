#!/bin/bash
#SBATCH --job-name=preproc-gsl
#SBATCH --partition=q-multi-tenant-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=/home/glabaio3/glabaio3user01/logs/preproc_gsl_%j.out
#SBATCH --error=/home/glabaio3/glabaio3user01/logs/preproc_gsl_%j.err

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

# === Step 1: Unzip raw frames ===
PHOENIX_ZIP="$HOME/data/phoenix_frames.zip"
PHOENIX_RAW="$HOME/data/phoenix_raw"
ANNOT_DIR="$HOME/data/phoenix-annot"
GBAI="$HOME/muti_LP_test/gbai"
OUTPUT="$GBAI/data/gsl"

mkdir -p "$PHOENIX_RAW"
mkdir -p "$OUTPUT"

if [ -f "$PHOENIX_ZIP" ]; then
    echo "=== Unzipping PHOENIX frames ==="
    unzip -o "$PHOENIX_ZIP" -d "$PHOENIX_RAW"
    echo "Unzip done"
else
    echo "WARNING: $PHOENIX_ZIP not found, assuming frames already at $PHOENIX_RAW"
fi

# === Step 2: Preprocess train split ===
echo ""
echo "=== Preprocessing train split ==="
cd "$GBAI"
python scripts/run_dwpose_phoenix.py \
  --frames_root "$PHOENIX_RAW" \
  --split train \
  --annot_dir "$ANNOT_DIR" \
  --max_samples 0 \
  --device cuda:0 \
  --output "$OUTPUT"

# === Step 3: Preprocess dev split ===
echo ""
echo "=== Preprocessing dev split ==="
python scripts/run_dwpose_phoenix.py \
  --frames_root "$PHOENIX_RAW" \
  --split dev \
  --annot_dir "$ANNOT_DIR" \
  --max_samples 0 \
  --device cuda:0 \
  --output "$OUTPUT"

# === Step 4: Preprocess test split ===
echo ""
echo "=== Preprocessing test split ==="
python scripts/run_dwpose_phoenix.py \
  --frames_root "$PHOENIX_RAW" \
  --split test \
  --annot_dir "$ANNOT_DIR" \
  --max_samples 0 \
  --device cuda:0 \
  --output "$OUTPUT"

echo ""
echo "=== All preprocessing complete ==="
ls -lh "$OUTPUT/"
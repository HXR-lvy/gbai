#!/bin/bash
# SignLLM H800 environment setup
#
# Usage: bash setup_env.sh

set -euo pipefail

CONDA_BASE="/home/glabaio3/glabaio3user01/miniconda3"
ENV_NAME="signllm"
SCRATCH_TMP="$HOME/tmp_pip"

echo "=== SignLLM H800 Environment Setup ==="

# 1. Source conda
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found at $CONDA_BASE"
    exit 1
fi

# 2. Create conda env (Python 3.10 for compatibility)
conda create -n "$ENV_NAME" python=3.10 -y
conda activate "$ENV_NAME"

# 3. Install PyTorch (CUDA 12.4 baseline 鈥?DO NOT upgrade driver)
# Use scratch temp dir 鈥?H800 root /tmp is only ~687 MB, too small for pip's GPU wheel extraction
mkdir -p "$SCRATCH_TMP"
export TMPDIR="$SCRATCH_TMP"
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir

# 3b. Recreate temp dir for next step
rm -rf "$SCRATCH_TMP" && mkdir -p "$SCRATCH_TMP"

# 4. Install project dependencies
pip install numpy matplotlib tqdm Pillow --no-cache-dir
rm -rf "$SCRATCH_TMP" && mkdir -p "$SCRATCH_TMP"

# 5. Install DWPose dependencies (for data preprocessing only)
pip install av easy_dwpose onnxruntime-gpu --no-cache-dir

# 5b. Final clean up
rm -rf "$SCRATCH_TMP"
export SCRATCH_TMP=""
unset TMPDIR

# 6. Verify
echo ""
echo "=== Verification ==="
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "from easy_dwpose import DWposeDetector; print('DWPose OK')" 2>/dev/null || echo "DWPose: not available (OK if only training)"
python -c "import av; print('PyAV OK')" 2>/dev/null || echo "PyAV: not available (OK if only training)"

echo ""
echo "=== Setup complete ==="
echo "Activate: conda activate $ENV_NAME"

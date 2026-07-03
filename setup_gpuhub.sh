#!/bin/bash
# SignLLM GPUHUB environment setup
# Usage: bash setup_gpuhub.sh

set -euo pipefail

echo "=== SignLLM GPUHUB Environment Setup ==="

# Create conda env (adjust python version as needed)
if command -v conda &> /dev/null; then
    ENV_NAME="signllm"
    conda create -n "$ENV_NAME" python=3.10 -y 2>/dev/null || echo "Environment may already exist"
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
else
    echo "No conda found, using system python"
    ENV_NAME=""
fi

# Install PyTorch (auto-detect CUDA)
if python -c "import torch.cuda; exit(not torch.cuda.is_available())" 2>/dev/null; then
    # CUDA available — install GPU version
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
    # CPU-only or check manually
    pip install torch torchvision
fi

# Install dependencies
pip install numpy matplotlib tqdm Pillow

echo ""
echo "=== Verification ==="
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import numpy, matplotlib, tqdm, PIL; print('Dependencies OK')"

echo ""
echo "=== Setup complete ==="
if [ -n "$ENV_NAME" ]; then
    echo "Activate: conda activate $ENV_NAME"
fi

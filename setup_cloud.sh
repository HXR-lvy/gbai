#!/bin/bash
# ============================================================
# Cloud GPU Setup Script for Sign Language Production
# ============================================================
# Tested on: Ubuntu 20.04/22.04 + CUDA 12.x
# Run: bash setup_cloud.sh
# ============================================================

set -e

echo "============================================"
echo " Sign Language Production - Cloud GPU Setup"
echo "============================================"

# ---- 1. Check environment ----
echo ""
echo "[1/5] Checking environment..."
python3 --version || { echo "ERROR: python3 not found"; exit 1; }
nvcc --version 2>/dev/null || echo "  WARN: nvcc not found, CUDA may not be in PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "  WARN: nvidia-smi not found"

# ---- 2. Install PyTorch (if not present) ----
echo ""
echo "[2/5] Installing PyTorch..."
python3 -c "import torch; print(f'  torch {torch.__version__} already installed')" 2>/dev/null || {
    echo "  Installing PyTorch with CUDA 12.1..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
}

# ---- 3. Install project dependencies ----
echo ""
echo "[3/5] Installing project dependencies..."
pip install numpy pyyaml matplotlib tqdm sentence-transformers

# Optional: VLM API support
pip install openai 2>/dev/null || echo "  openai skipped (API VLM)"

# Optional: better progress bar
pip install rich 2>/dev/null || echo "  rich skipped"

# ---- 4. Verify installation ----
echo ""
echo "[4/5] Verifying installation..."
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"

python3 -c "from sentence_transformers import SentenceTransformer; print('  sentence-transformers: OK')" 2>/dev/null || echo "  sentence-transformers will load on first use"

# ---- 5. Quick smoke test ----
echo ""
echo "[5/5] Running smoke test (CPU, 3 epochs, 50 samples)..."
cd "$(dirname "$0")"
python3 -c "
import sys; sys.path.insert(0, '.')
import torch, yaml
from src.data.dataset import build_datasets, collate_sign_batch
from src.models.text_encoder import MultilingualTextEncoder
from src.models.backbone import DiffusionTransformer
from src.models.diffusion import GaussianDiffusion
from src.training.trainer import DiffusionTrainer
from torch.utils.data import DataLoader

with open('configs/cloud_4090.yaml') as f:
    cfg = yaml.safe_load(f)

cfg['training']['epochs'] = 3
cfg['training']['batch_size'] = 4
cfg['diffusion']['timesteps'] = 50
cfg['vlm']['backend'] = 'none'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
te = MultilingualTextEncoder(output_dim=cfg['model']['text_dim'], freeze=True, device=str(device))
backbone = DiffusionTransformer(pose_dim=150, text_dim=384, d_model=256, nhead=4, num_layers=2, dim_feedforward=512)
diffusion = GaussianDiffusion(denoiser=backbone, timesteps=cfg['diffusion']['timesteps'], pose_dim=150)

lang_cfgs = cfg['languages']
train_ds = build_datasets(lang_cfgs, 'train', max_samples=50)
dev_ds = build_datasets(lang_cfgs, 'dev', max_samples=20)
train_loaders = {lang: DataLoader(ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=collate_sign_batch) for lang, ds in train_ds.items()}

trainer = DiffusionTrainer(config=cfg, diffusion=diffusion, text_encoder=te, train_loaders=train_loaders, dev_datasets=dev_ds, device=device)
trainer.train(epochs=3, vlm_eval_freq=100)
print('Smoke test PASSED')
" 2>&1 | tail -5

echo ""
echo "============================================"
echo " Setup complete!"
echo ""
echo " To start training (RTX 4090):"
echo "   python scripts/train.py --config configs/cloud_4090.yaml"
echo ""
echo " For A100/H800:"
echo "   python scripts/train.py --config configs/cloud_a100.yaml"
echo ""
echo " For inference:"
echo "   python scripts/infer.py --text 'hello world' --lang ASL --ckpt outputs/cloud/checkpoints/best_dev.pt"
echo "============================================"

# Qwen3.5 Sign Language Production (optional heavy training)
pip install "transformers>=5.2.0" peft accelerate sentencepiece


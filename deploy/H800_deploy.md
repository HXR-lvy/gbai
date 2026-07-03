# H800 Cluster Deployment Guide

This guide covers deploying the SignLLM bilingual reproduction project on the H800 Slurm cluster.

## Cluster Overview

| Item | Value |
|------|-------|
| GPU | NVIDIA H800 (80 GB) |
| Driver | 535.161.08 (old — **do not upgrade**) |
| CUDA | 12.4 (`module load cuda12.4`) |
| Scheduler | Slurm |
| Partition | `q-multi-tenant-0` |
| Default allocation | 1 GPU, 8 CPUs, 64 GB RAM, 24 hours |
| Home directory | `/home/glabaio3/glabaio3user01/` |
| SSH entry | `ssh -J glassbox@192.168.3.82 glabaio3user01@10.248.12.11` |

## Step 1: Connect

```bash
# First time — test jump host
ssh glassbox@192.168.3.82
# Password: glassbox

# Connect through jump host
ssh -J glassbox@192.168.3.82 glabaio3user01@10.248.12.11
# Jump host password: glassbox
# Entry node password: XyZUPbrH!
```

Tip: add to `~/.ssh/config`:

```
Host vpn-jump
  HostName 192.168.3.82
  User glassbox

Host h800
  HostName 10.248.12.11
  User glabaio3user01
  ProxyJump vpn-jump
```

Then: `ssh h800`

## Step 2: Upload the project

Use WinSCP or `scp` through the jump host:

```bash
scp -r -J glassbox@192.168.3.82 gbai/ glabaio3user01@10.248.12.11:~/gbai/
```

Only upload the clean project (see "What to upload" below). Skip large datasets during code upload — transfer data separately.

## Step 3: Create conda environment

On the entry node:

```bash
ssh h800

# Always source conda first
source /home/glabaio3/glabaio3user01/miniconda3/etc/profile.d/conda.sh

# Run setup
cd ~/gbai
bash setup_env.sh
```

Or manually:

```bash
conda create -n signllm python=3.10 -y
conda activate signllm
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy matplotlib tqdm Pillow
```

## Step 4: Verify environment

```bash
module load slurm
module load cuda12.4

# Interactive GPU test
srun --partition=q-multi-tenant-0 --nodes=1 --ntasks=1 \
  --cpus-per-task=8 --mem=64G --gres=gpu:1 --time=00:10:00 \
  bash -lc 'module purge && module load slurm cuda12.4 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate signllm && nvidia-smi && python -c "import torch; print(torch.cuda.is_available())"'
```

## Step 5: Upload datasets

Upload preprocessed DWPose data to `~/gbai/data/`:

```bash
# On local machine
scp -r -J glassbox@192.168.3.82 data/gsl/ glabaio3user01@10.248.12.11:~/gbai/data/gsl/
scp -r -J glassbox@192.168.3.82 data/csl/ glabaio3user01@10.248.12.11:~/gbai/data/csl/
```

## Step 6: Submit training jobs

```bash
module load slurm

# GSL single-language
sbatch ~/gbai/slurm/train_gsl.sh

# CSL single-language
sbatch ~/gbai/slurm/train_csl.sh

# Combined bilingual
sbatch ~/gbai/slurm/train_combined.sh
```

Monitor:

```bash
squeue -u $USER
tail -f ~/logs/signllm_*.out
```

## Step 7: Inference

```bash
sbatch ~/gbai/slurm/infer.sh
```

Or interactively:

```bash
srun --partition=q-multi-tenant-0 --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=16G --gres=gpu:1 --time=00:10:00 \
  bash -lc 'module purge && module load slurm cuda12.4 && source ~/miniconda3/etc/profile.d/conda.sh && conda activate signllm && cd ~/gbai && python infer_signllm.py --text "Hello" --ckpt outputs/gsl/best.pt --gif outputs/demo.gif'
```

## What to upload

Only these files are needed on the cluster:

```
gbai/
├── PROJECT.md
├── requirements.txt
├── setup_env.sh
├── paper/
│   └── 2405.pdf
├── data/              ← Preprocessed DWPose 385-dim datasets
│   ├── gsl/
│   └── csl/
├── models/
│   ├── __init__.py
│   ├── progressive_transformer.py
│   ├── text_tokenizer.py
│   └── signllm_loss.py
├── scripts/
│   ├── render_skeleton.py
│   ├── run_dwpose_phoenix.py   ← Only if re-processing on cluster
│   └── run_dwpose_csl.py       ← Only if re-processing on cluster
├── train_signllm.py
├── infer_signllm.py
└── slurm/
    ├── train_gsl.sh
    ├── train_csl.sh
    ├── train_combined.sh
    └── infer.sh
```

## Notes

- The driver `535.161.08` does not support CUDA 12.6+. Stick to `cuda12.4` + `torch==2.6.0+cu124`.
- Always `module load slurm` before any Slurm command.
- Always `source conda.sh` at every fresh login.
- The entry node has no GPU — training must run via `sbatch` or `srun`.
- Logs: adjust `--output` in sbatch scripts to your own `~/logs/` subdirectory.
- DWPose preprocessing (run_dwpose_*.py) requires `pip install easy_dwpose av onnxruntime-gpu`. This is NOT needed for training/inference — only for raw video/frame processing.

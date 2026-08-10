# Sign Language Production (SLP)

Multi-language text-to-sign-language animation using diffusion models with VLM quality evaluation.

## Pipeline

```
Text -> Text Encoder -> Diffusion Pose Generator -> Skeleton -> Animation (GIF/MP4)
                              |
                        VLM Quality Evaluator (training feedback)
```

## Supported Languages

| Language | Code | Text Language |
|----------|------|--------------|
| American Sign Language | ASL | English |
| German Sign Language | GSL | German |

---

## Cloud GPU Deployment

### One-Click Setup (Ubuntu + CUDA)

```bash
# 1. Upload project to cloud GPU
scp -r gbai/ user@cloud-server:/workspace/

# 2. SSH in and run setup
ssh user@cloud-server
cd /workspace/gbai
bash setup_cloud.sh

# 3. Start training (RTX 4090 24GB)
python scripts/train.py --config configs/cloud_4090.yaml

# Or A100/H800 (80GB)
python scripts/train.py --config configs/cloud_a100.yaml
```

### Docker

```bash
# Build
docker build -t slp-sign .

# Run (mount data directory)
docker run --gpus all -v $(pwd)/data:/workspace/data -v $(pwd)/outputs:/workspace/outputs slp-sign
```

### Manual Setup

```bash
pip install torch numpy pyyaml matplotlib tqdm sentence-transformers openai
```

### Configurations

| Config | GPU | batch_size | d_model | params | VLM auto-select |
|--------|-----|-----------|---------|--------|----------------|
| `configs/default.yaml` | Any (dev) | 16 | 512 | ~9.3M | — |
| `configs/cloud_32gb.yaml` | A10/L40S 32GB | 24 | 512 | ~9.3M | Qwen3.5-4B |
| `configs/cloud_4090.yaml` | RTX 4090 24GB | 16 | 512 | ~9.3M | Qwen3.5-4B |
| `configs/cloud_a100.yaml` | A100 80GB | 32 | 768 | ~28M | Qwen3.5-4B |

---

## Local Development

### Quick Test

```bash
python scripts/train.py --config configs/default.yaml --max_samples 500 --device cuda
```

### Inference

```bash
python scripts/infer.py \
  --text "hello world" \
  --lang ASL \
  --ckpt outputs/checkpoints/best_dev.pt \
  --out outputs/hello.gif
```

### VLM Evaluation (requires API key)

```bash
export OPENAI_API_KEY="sk-..."
python scripts/eval_vlm.py \
  --ckpt outputs/checkpoints/best_vlm.pt \
  --num_samples 30
```

---

## Project Structure

```
gbai/
├── configs/
│   ├── default.yaml         # Dev/local config
│   ├── cloud_4090.yaml      # RTX 4090 optimized
│   └── cloud_a100.yaml      # A100/H800 optimized
├── src/
│   ├── data/dataset.py      # Data loading (.text + .skels)
│   ├── models/
│   │   ├── text_encoder.py  # Multilingual encoder (sentence-transformers)
│   │   ├── backbone.py      # DiffusionTransformer
│   │   └── diffusion.py     # DDPM/DDIM diffusion
│   ├── evaluation/
│   │   ├── vlm_local.py     # Qwen3.5 local evaluator
│   │   ├── vlm_api.py       # GPT-4V/Claude/Gemini API evaluator
│   │   └── metrics.py       # MSE, DTW
│   ├── rendering/skeleton.py
│   ├── training/
│   │   ├── trainer.py       # Training loop + AMP
│   │   └── losses.py        # Hand-weighted MSE
│   └── inference/pipeline.py
├── scripts/
│   ├── train.py
│   ├── infer.py
│   └── eval_vlm.py
├── setup_cloud.sh           # Cloud GPU one-click setup
├── Dockerfile               # Docker support
├── data/                    # ASL + GSL datasets
├── requirements.txt
└── README.md
```

## Data Format

- `*.text`: One sentence per line
- `*.skels`: One pose sequence per line, space-separated 151-dim frame vectors

Frame (151 dims): body(66) + lh(42) + rh(42) + counter(1)

## References

- Fang et al. SignLLM. ICCV 2025 Workshop.
- Ho et al. Denoising Diffusion Probabilistic Models. NeurIPS 2020.
- Song et al. Denoising Diffusion Implicit Models. ICLR 2021.

## Qwen3.5 Sign Language Production (new route)

The diffusion generator is frozen as a comparison baseline only. The new production route is:

```
Text -> Qwen3.5-4B-Base (LoRA) -> sign tokens -> VQ-VAE decoder -> skeleton -> animation
```

Training:
```bash
python scripts/train_sign_tokenizer.py --config configs/qwen_slp.yaml
python scripts/prepare_sign_tokens.py --config configs/qwen_slp.yaml
python scripts/train_qwen_slp.py --config configs/qwen_slp.yaml
```

Inference:
```bash
python scripts/infer_qwen_slp.py --text "hello world" --lang ASL --config configs/qwen_slp.yaml
```

Evaluation:
```bash
python scripts/eval_sign.py --kind qwen --config configs/qwen_slp.yaml --vlm
```


## Hierarchical Sign-Flow with Physics-RL (final route)

The final architecture separates semantic planning from low-level detail:

```
Text + Language Tag
  -> Qwen3.5 Planner: coarse semantic/kinematic plan tokens + duration
  -> Flow-DiT: conditional flow matching, continuous 150D skeleton
  -> MANO-IK Refiner: bone-length and joint-angle physical constraints
  -> Multi-objective GRPO: semantic / physical / hand reward alignment
```

Training order:

```bash
python scripts/train_hierarchical_tokenizer.py --config configs/qwen_slp_v2.yaml
python scripts/prepare_planner_tokens.py --config configs/qwen_slp_v2.yaml
python scripts/train_qwen_planner.py --config configs/qwen_slp_v2.yaml
python scripts/train_flow_dit.py --config configs/qwen_slp_v2.yaml
python scripts/train_grpo.py --config configs/qwen_slp_v2.yaml --mode qwen
```

Inference:

```bash
python scripts/infer_hierarchical_slp.py --text "hello world" --lang ASL --config configs/qwen_slp_v2.yaml
python scripts/eval_sign.py --kind hierarchical --config configs/qwen_slp_v2.yaml --vlm
```

The old mean-residual AE + post-hoc k-means + Qwen-direct-token route remains
available in `configs/qwen_slp.yaml` as a baseline; new training uses
`configs/qwen_slp_v2.yaml`.

To check the skeleton connections against the official Prompt2Sign model and render a training-set GIF:

```bash
python scripts/verify_keypoint_connections.py --lang asl --index 0
```


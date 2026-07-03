# SignLLM Bilingual Reproduction Project

Reproduction of [SignLLM: Sign Language Production Large Language Models](https://arxiv.org/abs/2405.10718) (ICCV 2025 Workshop) for **German Sign Language (GSL)** and **Cantonese Sign Language (CSL)**.

## Architecture

```
Text/Gloss Input → Progressive Transformer (Enc-Dec + Counter Decoding) → Skeleton Pose Sequence
```

The core model is a **Progressive Transformer** (Saunders ECCV 2020): text tokens go through a Transformer Encoder, then a Progressive Decoder autoregressively generates pose frames. A counter-decoding mechanism terminates the sequence.

## Skeleton Format (frame_dim = 385)

Both GSL and CSL use DWPose extracted keypoints:

| Component | Keypoints | Values | Description |
|-----------|-----------|--------|-------------|
| Body | 18 | 36 xy + 18 scores | COCO-18: nose, neck, shoulders, elbows, wrists, hips, knees, ankles, eyes, ears |
| Left Hand | 21 | 42 xy + 21 scores | Full finger joints |
| Right Hand | 21 | 42 xy + 21 scores | Full finger joints |
| Face | 68 | 136 xy + 68 scores | Face mesh subset |
| Frame Counter | - | 1 | Linear progress 0→1 |
| **Total** | **128** | **385** | |

All coordinates centered at -0.5. Scores clipped to [0, 1].

## Data Pipeline

```
┌─────────────────────────────────────────────────────┐
│ GSL (PHOENIX-2014T)                                  │
│   Frame images → run_dwpose_phoenix.py → data/gsl/  │
├─────────────────────────────────────────────────────┤
│ CSL (Cantonese)                                      │
│   MP4 videos  → run_dwpose_csl.py     → data/csl/   │
└─────────────────────────────────────────────────────┘
```

### Dataset Files

Each dataset directory contains:

| File | Content |
|------|---------|
| `train.skels` | One line per sample — space-separated 385-dim frame vectors concatenated |
| `train.text` | Spoken-language text (German sentence / Cantonese gloss) |
| `train.gloss` | Sign language gloss labels |
| `train.files` | Recording identifiers |
| `dev.skels` / `dev.text` / ... | Dev split (subset of train) |

## Training

Three supported modes:

```bash
# Single-language (GSL)
python train_signllm.py --data_dir data/gsl --frame_dim 385 --epochs 50 --out_dir outputs/gsl

# Single-language (CSL)
python train_signllm.py --data_dir data/csl --frame_dim 385 --epochs 50 --out_dir outputs/csl

# Combined bilingual (single shared model)
python train_signllm.py --mode combined \
  --combined_data "GSL:data/gsl,CSL:data/csl" \
  --frame_dim 385 --epochs 50 --out_dir outputs/combined
```

Key hyperparameters:

| Parameter | Default | Notes |
|-----------|---------|-------|
| d_model | 512 | Hidden dimension |
| nhead | 8 | Attention heads |
| num_encoder_layers | 2 | Encoder depth |
| num_decoder_layers | 2 | Decoder depth |
| dim_feedforward | 2048 | FFN dimension |
| batch_size | 8 | Per GPU batch |
| lr | 1e-4 | AdamW learning rate |

## Inference

```bash
python infer_signllm.py \
  --text "und nun die wettervorhersage fuer morgen" \
  --ckpt outputs/gsl/best.pt \
  --gif outputs/gsl/demo.gif
```

Output: `pred.npy` (skeleton), `pred_counters.npy` (frame counters), `demo.gif` (animation).

## Skeleton Visualization

```bash
python scripts/render_skeleton.py \
  --pose outputs/gsl/pred.npy \
  --connections data/connections.json \
  --out outputs/gsl/skeleton.mp4 --fps 25
```

Without `--connections`, renders 128 joint points. With a connections JSON, draws stick-figure bones.

## Project Structure

```
gbai/
├── PROJECT.md                  # This document
├── requirements.txt            # Python dependencies
├── setup_env.sh                # H800 conda environment setup
├── paper/2405.pdf              # SignLLM paper
├── data/
│   ├── gsl/                    # GSL DWPose-processed (385-dim with face)
│   └── csl/                    # CSL DWPose-processed (385-dim with face)
├── models/
│   ├── progressive_transformer.py  # Enc-Dec + Counter Decoding
│   ├── text_tokenizer.py           # Word-level tokenizer
│   └── signllm_loss.py             # MSE / RL / PLC loss
├── scripts/
│   ├── run_dwpose_phoenix.py       # PHOENIX frame dirs → DWPose → skels
│   ├── run_dwpose_csl.py           # CSL mp4 videos → DWPose → skels
│   └── render_skeleton.py          # skels → stick-figure video/GIF
├── train_signllm.py            # Training entry point
├── infer_signllm.py            # Inference entry point
├── slurm/
│   ├── train_gsl.sh
│   ├── train_csl.sh
│   ├── train_combined.sh
│   └── infer.sh
└── deploy/
    └── H800_deploy.md          # Step-by-step H800 deployment guide
```

## References

- Fang et al. **SignLLM: Sign Language Production Large Language Models.** arXiv:2405.10718, ICCV 2025 Workshop.
- Saunders et al. **Progressive Transformers for End-to-End Sign Language Production.** ECCV 2020.
- [Prompt2Sign Dataset](https://github.com/SignLLM/Prompt2Sign)
- [DWPose](https://github.com/IDEA-Research/DWPose)

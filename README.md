# SignLLM Tiny Demo on GPUHub

This repository contains a small, practical demo for the paper **SignLLM: Sign Language Production Large Language Models**. It does not reproduce the full SignLLM system. Instead, it demonstrates the core pipeline:

```text
text input -> skeleton pose sequence -> animated visualization
```

The demo uses the preprocessed PHOENIX files already present in this folder.

## What This Demo Covers

- Loads `phoenix-pre/phoenix/*.text` and `*.skels`.
- Resamples each skeleton sequence to a fixed number of frames.
- Trains a tiny text-to-pose MLP with TF-IDF text features.
- Saves a checkpoint, predicted skeleton array, and GIF animation.

It intentionally omits the full paper's MLSF, Prompt2LangGloss, multilingual large-scale training, and RL Priority Learning Channel.

## GPUHub Setup

Upload this folder to GPUHub, then install dependencies:

```bash
pip install -r requirements.txt
```

Recommended environment:

- Python 3.10+
- CUDA-enabled PyTorch if a GPU is available

## Run

One-command GPUHub demo:

```bash
bash run_gpu_demo.sh
```

You can override defaults without editing the script:

```bash
MAX_SAMPLES=500 EPOCHS=10 TEXT="und nun die wettervorhersage fuer morgen" bash run_gpu_demo.sh
```

Prepare a small PHOENIX demo dataset:

```bash
python prepare_data.py --data_dir phoenix-pre/phoenix --max_samples 1000 --frames 64
```

Train the demo model:

```bash
python train_demo.py --data outputs/phoenix_demo.npz --epochs 30 --batch_size 16
```

Run inference and render an animation:

```bash
python infer_demo.py --text "und nun die wettervorhersage fuer morgen" --ckpt outputs/best.pt
```

Expected outputs:

- `outputs/phoenix_demo.npz`
- `outputs/best.pt`
- `outputs/vectorizer.pkl`
- `outputs/pred.npy`
- `outputs/demo.gif`

## Quick Overfit Check

Before a longer run, verify that the model can overfit a tiny subset:

```bash
python prepare_data.py --data_dir phoenix-pre/phoenix --max_samples 32 --dev_samples 32 --frames 64 --out outputs/phoenix_tiny.npz
python train_demo.py --data outputs/phoenix_tiny.npz --epochs 50 --batch_size 8
```

The training loss should drop clearly. This is a sanity check for the data pipeline and model wiring, not a quality benchmark.

## Notes

- The PHOENIX skeleton frame dimension is inferred automatically from `.skels`; in this copy it is `151`.
- For visualization, the first channel is skipped when the frame looks like `1 + N * 3`, and the remaining values are plotted as 3D keypoints projected to 2D.
- The model predicts fixed-length skeleton sequences, so it is suitable for a minimal demo rather than faithful long-form signing.

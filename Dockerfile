FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

WORKDIR /workspace

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
RUN pip install --no-cache-dir \
    numpy pyyaml matplotlib tqdm \
    sentence-transformers openai

# Copy project
COPY . /workspace/

RUN pip install --no-cache-dir 'transformers>=5.2.0' peft accelerate sentencepiece

# Default command
CMD ["python", "scripts/train.py", "--config", "configs/cloud_4090.yaml"]

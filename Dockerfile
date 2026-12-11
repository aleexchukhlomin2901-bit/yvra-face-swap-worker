FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 FACEFUSION_DIR=/facefusion

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3-pip git ffmpeg curl ca-certificates \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# FaceFusion (код + зависимости с CUDA-ускорением).
RUN git clone --depth 1 https://github.com/facefusion/facefusion /facefusion \
    && cd /facefusion \
    && python -m pip install --no-cache-dir -U pip \
    && python install.py --onnxruntime cuda

# Клиент RunPod.
RUN python -m pip install --no-cache-dir "runpod>=1.6.0"

COPY handler.py /handler.py

CMD ["python", "/handler.py"]

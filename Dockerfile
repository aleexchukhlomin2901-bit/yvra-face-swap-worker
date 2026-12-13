# Покадровый Face Swap worker (обход видео-писателя FaceFusion).
# Меняем лицо моделью insightface inswapper_128 кадр за кадром,
# видео собираем сами через ffmpeg (libx264, yuv420p).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev build-essential \
      ffmpeg libgl1 libglib2.0-0 libgomp1 wget unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install -U pip wheel setuptools cython numpy

# insightface подтягивает CPU-версию onnxruntime — убираем её и ставим GPU-версию.
RUN python3 -m pip install --no-cache-dir opencv-python-headless insightface
RUN python3 -m pip uninstall -y onnxruntime || true
RUN python3 -m pip install --no-cache-dir "onnxruntime-gpu==1.19.2" "runpod>=1.6.0"

# Модели скачиваем на этапе сборки (inswapper_128.onnx + buffalo_l).
COPY download_models.py /download_models.py
RUN python3 /download_models.py

COPY handler.py /handler.py

CMD ["python3", "/handler.py"]

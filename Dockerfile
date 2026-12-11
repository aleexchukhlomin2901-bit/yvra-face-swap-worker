FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 FACEFUSION_DIR=/facefusion

# Python 3.12 через deadsnakes + системные библиотеки для OpenCV/ONNX.
RUN apt-get update && apt-get install -y --no-install-recommends \
      software-properties-common gnupg ca-certificates curl git ffmpeg \
      libgl1 libglib2.0-0 libgomp1 \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.12 /usr/bin/python \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

# FaceFusion с CUDA-ускорением (правильная команда установки из документации).
RUN git clone --depth 1 https://github.com/facefusion/facefusion /facefusion \
    && cd /facefusion \
    && python -m pip install --no-cache-dir -U pip \
    && python install.py cuda@12

RUN python -m pip install --no-cache-dir "runpod>=1.6.0"

COPY handler.py /handler.py

CMD ["python", "/handler.py"]


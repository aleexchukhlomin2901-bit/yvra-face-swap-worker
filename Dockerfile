FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      wget curl git ffmpeg libgl1 libglib2.0-0 libgomp1 bzip2 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Miniconda (FaceFusion install.py требует активированное conda-окружение).
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh \
    && bash /tmp/mc.sh -b -p /opt/conda && rm /tmp/mc.sh

RUN /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && /opt/conda/bin/conda create -y -n facefusion -c conda-forge python=3.11

RUN git clone --depth 1 --branch 3.4.2 https://github.com/facefusion/facefusion /facefusion

RUN bash -lc "source /opt/conda/etc/profile.d/conda.sh && conda activate facefusion && cd /facefusion && python -m pip install -U pip && python install.py --onnxruntime cuda"

RUN /opt/conda/envs/facefusion/bin/python -m pip install --no-cache-dir "runpod>=1.6.0"

ENV PATH=/opt/conda/envs/facefusion/bin:/opt/conda/bin:$PATH

COPY handler.py /handler.py

CMD ["/opt/conda/envs/facefusion/bin/python", "/handler.py"]



# torch 2.7.1 (CUDA 12.6) ships sm_70 kernels for the Tesla V100; the 2.11
# wheels are built for sm_75+ only.
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

WORKDIR /app

# Install Python dependencies. torch/torchvision are already supplied by the
# base image with CUDA support; pip keeps them because the +cu126 local version
# still satisfies the ==2.7.1 requirement. The base image uses an externally
# managed Python (PEP 668), so --break-system-packages is required for the
# remaining packages.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir --break-system-packages -r /app/requirements.txt

# Inference assets plus the training stack. Training data is not copied;
# mount it at run time.
COPY models /app/models
COPY weights /app/weights
COPY example /app/example
COPY dataset.py /app/dataset.py
COPY train.py /app/train.py

RUN mkdir -p /app/plots /tmp/matplotlib && \
    chown -R 1000:1000 /app /tmp/matplotlib
USER 1000:1000

CMD ["python", "models/CVAE.py"]

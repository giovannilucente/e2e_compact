# torch 2.7.1 (CUDA 12.6) ships sm_70 kernels for the Tesla V100; the 2.11
# wheels are built for sm_75+ only.
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

# Proxy for builds on a locked-down network. Docker forwards these from the
# build environment; no value is baked into the image.
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY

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

# Only the environment is baked into the image. The repository is bind-mounted
# at /app at run time, so edits on the host are visible in the container without
# rebuilding:
#
#   docker run --rm --gpus all -v "$PWD:/app" driver-inference:latest

RUN mkdir -p /tmp/matplotlib && chown 1000:1000 /tmp/matplotlib
USER 1000:1000

CMD ["python", "models/driver.py"]

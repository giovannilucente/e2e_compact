# Default build targets sm_75+ (Turing and newer). For Tesla V100 (sm_70),
# build with the args shown in the README:
#   --build-arg BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
#   --build-arg REQUIREMENTS=requirements-v100.txt
ARG BASE_IMAGE=pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

WORKDIR /app

# Install Python dependencies. torch/torchvision are already supplied by the
# base image with CUDA support; pip keeps them because the +cuXXX local version
# still satisfies the ==x.y.z requirement. The base image uses an externally
# managed Python (PEP 668), so --break-system-packages is required for the
# remaining packages.
ARG REQUIREMENTS=requirements.txt
COPY ${REQUIREMENTS} /app/requirements.txt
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

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

WORKDIR /app

# Install Python dependencies. torch/torchvision are already supplied by the
# base image with CUDA support; pip keeps them because 2.11.0+cu128 satisfies
# the ==2.11.0 requirement. The base image uses an externally managed Python
# (PEP 668), so --break-system-packages is required for the remaining packages.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir --break-system-packages -r /app/requirements.txt

# Only the files needed by the inference test are copied into the image.
COPY models /app/models
COPY results /app/results
COPY episode_2131 /app/episode_2131

RUN mkdir -p /app/inference_results /tmp/matplotlib && \
    chown -R 1000:1000 /app /tmp/matplotlib
USER 1000:1000

CMD ["python", "models/CVAE.py"]

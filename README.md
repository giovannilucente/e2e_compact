# End-to-end trajectory prediction — single-frame inference and training

Minimal repository for an end-to-end trajectory prediction model.

The inference model is a conditional variational autoencoder (CVAE) that receives **one front-camera image only**. It does not use navigation commands, waypoints, maps, vehicle state, or a history of past trajectories. At generation time the image is the sole conditioning input.

The repository contains:

- the CVAE model definition and the trained checkpoint,
- a deterministic `Driver` model (`models/driver.py`) with the same single-frame input and trajectory output,
- a training script (`train.py`) for the `Driver` model,
- two samples from the `example/` folder,
- a `main()` test that runs both CVAE samples and saves prediction plots,
- a Docker environment with every runtime dependency.

Training code is in `train.py`; the container's default command remains the inference test.

---

## Requirements

- Docker
- Git
- Optional: an NVIDIA GPU with a working driver and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  for GPU inference

The test also runs on CPU, just more slowly. The model is small, so CPU inference is practical.

Disk space: the CUDA base image is large (the base layer alone is about 4.1 GB), so allow roughly 8–10 GB for the build.

---

## Quick start

### 1. Clone the repository

Clone the repository using its Git URL and put it in a local directory named
`cvae-inference`:

```bash
git clone https://github.com/giovannilucente/e2e_compact.git cvae-inference
cd cvae-inference
```

Before building, confirm that the weights and example samples are present:

```bash
ls -lh weights/best_model.pt
ls example/sample_0000/front_left.png
ls example/sample_0100/front_left.png
```

Both sample directories and the checkpoint are required by the test.

### 2. Build the Docker image

```bash
docker build -t cvae-inference:latest .
```

The first build downloads the PyTorch CUDA runtime image and installs the few additional Python packages. Later builds are cached and much faster.

The image contains the environment only; the repository is not copied into it. The source is bind-mounted at `/app` at run time, so edits on the host are visible in the container immediately and no rebuild is needed.

If the machine is behind a proxy, pass it to the build. Docker forwards `HTTP_PROXY` and `HTTPS_PROXY` from your shell environment; otherwise use the `--build-arg` form:

```bash
docker build \
  --build-arg HTTP_PROXY=http://proxy:3128 \
  --build-arg HTTPS_PROXY=http://proxy:3128 \
  -t cvae-inference:latest .
```

### 3. Run the inference test

Mount the repository at `/app`, the image's working directory, and run the container:

```bash
mkdir -p plots

docker run --rm --gpus all \
  -v "$PWD:/app" \
  cvae-inference:latest
```

`--gpus all` is optional. Omit it to run on CPU:

```bash
docker run --rm \
  -v "$PWD:/app" \
  cvae-inference:latest
```

The image's default command is:

```bash
python models/CVAE.py
```

so no command needs to be passed to `docker run`. The plots are written to the mounted `plots/` directory on the host.

For an interactive shell, add `-it` and pass `bash`:

```bash
docker run --rm -it --gpus all \
  -v "$PWD:/app" \
  cvae-inference:latest bash
```

### 4. Check the result

The container prints one line per sample and then `Test passed`:

```text
Device: cuda
Weights: /app/weights/best_model.pt
Example: /app/example (2 samples)
[sample_0000] predicted (64, 30, 2) | endpoint: x=1.61±0.02 m, y=-0.02±0.02 m | plot: /app/plots/sample_0000_predictions.png
[sample_0100] predicted (64, 30, 2) | endpoint: x=19.03±0.01 m, y=0.70±0.01 m | plot: /app/plots/sample_0100_predictions.png
Test passed. Plots saved to /app/plots
```

Exact endpoint values can differ slightly with hardware, PyTorch version, and floating-point behavior. The command exits non-zero if any check fails.

Two plots are written to the mounted host directory:

```text
plots/
├── sample_0000_predictions.png
└── sample_0100_predictions.png
```

Each plot shows the front-camera image on the left and the 64 sampled future trajectories on the right. Both axes use the same scale, so 1 m forward and 1 m laterally occupy the same distance.

---

## Example predictions

These are the plots produced by the test for the two samples.

**`sample_0000` — nearly stopped scene:**

![sample_0000 predicted trajectories](plots/sample_0000_predictions.png)

**`sample_0100` — moving scene:**

![sample_0100 predicted trajectories](plots/sample_0100_predictions.png)

---

## What the test does

For each of the two samples, `models/CVAE.py`:

1. Loads `front_left.png`.
2. Resizes the shorter side to 256 pixels and center-pads or center-crops it to 256×256.
3. Runs the image through the CVAE prior and decoder — no posterior encoder and no ground-truth trajectory are used.
4. Samples 64 future trajectories of 30 steps, each step being a 2D delta.
5. Converts the normalized deltas to meters with `cumsum(delta * 10.0)`.
6. Verifies:
   - the output shape is `(64, 30, 2)`,
   - all values are finite,
   - the mean endpoint is forward (`x > 0`),
   - the sampled endpoints have non-zero spread.
7. Saves a two-panel PNG with the camera image and the trajectories.

The camera image is the only per-sample input used by inference. The other files in each sample directory (`action.json`, `map.png`, waypoint files, other cameras) are left in place because they are part of the original data, but they are not read by this test.

The black line in the right-hand plot is the mean of the 64 samples. The red star is the vehicle origin. Axes are in meters: `x` forward, `y` left.

---

## Training

`train.py` trains the deterministic `Driver` model (`models/driver.py`) on `DatasetE2E` (`dataset.py`) with an L1 loss. The current front-camera frame is the only model input, and the target is the dataset's normalized per-step displacement (`metres / 10`). The model's output uses the same convention.

`dataset.py` needs `tqdm`, which is installed from `requirements.txt`. The dataset itself is not part of the image; mount it when training.

On the host:

```bash
python train.py --data-root /path/to/training_dataset --epochs 50 --batch-size 16
```

In the container, mount the repository (so the code and `weights/` are the host's) and the dataset read-only:

```bash
docker run --rm --gpus all \
  -v "$PWD:/app" \
  -v /path/to/training_dataset:/data:ro \
  cvae-inference:latest \
  python train.py --data-root /data --epochs 50
```

The checkpoint is written to the host's `weights/driver.pt`. The container user is UID 1000, so the host directory must be writable by that user (see Troubleshooting).

Add `--no-pretrained` to avoid downloading ImageNet weights. The best checkpoint is written to `weights/driver.pt`; it stores the model state dict and the `model_kwargs` needed to rebuild the model.

The self-contained model test needs neither the dataset nor the checkpoint:

```bash
docker run --rm -v "$PWD:/app" cvae-inference:latest python models/driver.py
```

---

## Model and checkpoint

| Item | Value |
|---|---|
| Model | Single-frame conditional VAE (`CVAE`) |
| Conditioning input | One `front_left.png` image, RGB 256×256 |
| Future trajectory | 30 steps × 2D deltas |
| Sampled trajectories | 64 |
| `hidden_dim` | 32 |
| `latent_dim` | 64 |
| `input_dim` | 2 |
| `input_len` | 30 |
| `img_size` | 256 |
| `pretrained` | `False` |
| Delta scale | 10.0 |
| Weights | `weights/best_model.pt` (~43 MB) |

Architecture outline:

- A ResNet-18 backbone tokenizes the image. It is constructed without pretrained weights, matching the checkpoint.
- Image tokens condition a transformer encoder/decoder through cross-attention.
- During generation, the image is passed through the prior head `pri(c)` to produce the latent distribution; the decoder consumes the sampled latent and the image tokens.
- The trajectory vector tokenizer and posterior encoder are part of the model definition but are not used for generation.

The model configuration in `main()` is intentionally matched to the checkpoint. Changing `hidden_dim`, `input_dim`, `input_len`, `img_size`, or `latent_dim` will make `load_state_dict` fail.

---

## Front camera

The model consumes one image from the vehicle's front camera (`front_left`), an e-con Systems AR0233-based GMSL module. The figures below are the module's published sensor and lens specifications.

| Item | Value |
|---|---|
| Native resolution | 1920 × 1080 (16:9) |
| Sensor | onsemi AR0233AT, 1/2.5", 3 µm pixels |
| Lens | Fixed-focus M12 (S-mount) |
| Field of view | 129.7° diagonal, 110.65° horizontal, 61.16° vertical |
| Shutter | Rolling |

No calibrated intrinsic matrix or focal length is published for this camera, so the values above are the lens field of view rather than a camera model. Inference does not use intrinsics: the image is resized and center-cropped to 256 × 256, so the network sees roughly the central 78° of the horizontal field of view.

---

## Repository layout

```text
cvae-inference/
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── LICENSE
├── README.md
├── dataset.py
├── train.py
├── models/
│   ├── CVAE.py
│   └── driver.py
├── weights/
│   ├── best_model.pt
│   └── driver.pt        # created by train.py
├── example/
│   ├── sample_0000/
│   │   ├── front_left.png
│   │   ├── action.json
│   │   ├── map.png
│   │   ├── observation_state_vehicle.json
│   │   ├── observation_state_waypoints.json
│   │   └── ... other camera images
│   └── sample_0100/
│       └── ... same structure
└── plots/          # created by the test
    ├── sample_0000_predictions.png
    └── sample_0100_predictions.png
```

`plots/` is a host-side output directory. Because the repository is mounted at `/app`, the plots are written here directly. The directory is excluded from the Docker build context.

---

## Docker image contents

- Base: `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime`
- Installed from `requirements.txt`:
  - `torch==2.7.1`
  - `torchvision==0.22.1`
  - `numpy==2.2.6`
  - `pillow==13.0.0`
  - `matplotlib==3.11.2`
  - `tqdm==4.67.3`
- `torch 2.7.1` is pinned because it still provides `sm_70` kernels for the Tesla V100; it also runs on sm_75+ GPUs.
- Copied into the image:
  - `requirements.txt` (used at build time)
- Not copied: the source tree, weights, examples, and data. The repository is bind-mounted at `/app` at run time, so the image stays small and host edits apply immediately.
- Working directory: `/app`
- Default user: UID/GID `1000:1000`
- Matplotlib uses the non-interactive `Agg` backend, so no display is required.
- Proxy settings are accepted as build arguments and are not stored in the image.

Mount the repository at `/app`, and the training data wherever you keep it. Nothing from the working tree is baked in.

---

## Troubleshooting

### Docker cannot access the GPU

If Docker reports an error such as:

```text
could not select device driver "" with capabilities: [[gpu]]
```

the NVIDIA Container Toolkit is not installed or Docker was not restarted after installation. Verify the host first:

```bash
nvidia-smi
docker run --rm --gpus all pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime nvidia-smi
```

If the second command fails, fix the NVIDIA Container Toolkit setup. Alternatively, omit `--gpus all` and run on CPU.

### Permission denied when writing plots or checkpoints

The image runs as UID/GID `1000:1000`. If your host user has a different UID/GID, the container cannot write into the mounted repository. Either make the output directories writable:

```bash
mkdir -p plots weights
chmod 777 plots weights
```

or run the container as your own user (the mounted directory must be writable by that user):

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e MPLCONFIGDIR="/tmp/matplotlib-$(id -u)" \
  -v "$PWD:/app" \
  cvae-inference:latest
```

### Missing weights or episode

The test raises `FileNotFoundError` if the checkpoint or one of the two sample directories is missing. Confirm the paths shown in the Quick start section. These assets must be present in the mounted repository. The same error for `models/CVAE.py` itself means the repository was not mounted at `/app` (the `-v "$PWD:/app"` flag is missing).

### The build is slow

The base image contains CUDA, cuDNN, and PyTorch and is several gigabytes. The first build is dominated by that download. Subsequent builds reuse the cached layers.

### Inspecting a failed run

Run the container without `--rm` to keep it, then inspect the logs and files:

```bash
docker run --name cvae-inference-test --gpus all \
  -v "$PWD:/app" \
  cvae-inference:latest

docker logs cvae-inference-test
docker rm cvae-inference-test
```

---

## Notes and limitations

- The released checkpoint was selected for trajectory reconstruction; the dataset used to reproduce it is not included.
- The 64 trajectories from this checkpoint have low diversity: the sampled endpoints are very close to each other. The plots therefore show a tight bundle around the mean rather than a clearly multimodal distribution. The image-conditioned mean speed still differs strongly between the two samples (a nearly stopped scene versus a moving scene).
- Predictions are in the vehicle frame at the current frame: `x` forward, `y` left, in meters, over 30 future steps.
- The model expects the same preprocessing used during training: shorter side resized to 256, then center-padded or center-cropped to 256×256.

---

## License

Released under the [MIT License](LICENSE). You are free to use, modify, and redistribute this repository, including the model definition, the checkpoint, and the example samples, with attribution and without warranty.

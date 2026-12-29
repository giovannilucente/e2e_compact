# End-to-end trajectory prediction — single-frame inference and training

Minimal repository for end-to-end trajectory prediction from a single front-camera image.

It contains two inference models:

- **`Driver`** — a deterministic ResNet-18 + transformer model that predicts one trajectory (`models/driver.py`, `weights/driver.pt`). It is trained with `train.py` (L1 loss) and can be fine-tuned on Waymo with `dataset_waymo.py` and `train_waymo.py`.
- **`CVAE`** — a conditional variational autoencoder that samples 64 future trajectories from the same image (`models/CVAE.py`, `weights/CVAE.pt`). It is kept as the reference model; its training script is not included in this repository yet.

Both models receive **one front-camera image only**. They do not use navigation commands, waypoints, maps, vehicle state, or a history of past trajectories.

The repository also contains:

- three samples from the `example/` folder,
- a `main()` test for each model that runs every sample and saves prediction plots,
- a Docker environment with every runtime dependency.

Training code is in `train.py` (from scratch) and `train_waymo.py` (fine-tuning); the container's default command is the `Driver` inference test.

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
`driver-inference`:

```bash
git clone https://github.com/giovannilucente/e2e_compact.git driver-inference
cd driver-inference
```

Before building, confirm that the weights and example samples are present:

```bash
ls -lh weights/driver.pt
ls -lh weights/CVAE.pt
ls example/sample_0000/front_left.png
ls example/sample_0100/front_left.png
ls example/sample_0200/front_left.png
```

Both checkpoints and the sample directories are required by the tests.

### 2. Build the Docker image

```bash
docker build -t driver-inference:latest .
```

The first build downloads the PyTorch CUDA runtime image and installs the few additional Python packages. Later builds are cached and much faster.

The image contains the environment only; the repository is not copied into it. The source is bind-mounted at `/app` at run time, so edits on the host are visible in the container immediately and no rebuild is needed.

If the machine is behind a proxy, pass it to the build. Docker forwards `HTTP_PROXY` and `HTTPS_PROXY` from your shell environment; otherwise use the `--build-arg` form:

```bash
docker build \
  --build-arg HTTP_PROXY=http://proxy:3128 \
  --build-arg HTTPS_PROXY=http://proxy:3128 \
  -t driver-inference:latest .
```

### 3. Run the inference test

Mount the repository at `/app`, the image's working directory, and run the container:

```bash
mkdir -p plots

docker run --rm --gpus all \
  -v "$PWD:/app" \
  driver-inference:latest
```

`--gpus all` is optional. Omit it to run on CPU:

```bash
docker run --rm \
  -v "$PWD:/app" \
  driver-inference:latest
```

The image's default command is:

```bash
python models/driver.py
```

so no command needs to be passed to `docker run`. The plots are written to the mounted `plots/` directory on the host.

For an interactive shell, add `-it` and pass `bash`:

```bash
docker run --rm -it --gpus all \
  -v "$PWD:/app" \
  driver-inference:latest bash
```

### 4. Check the result

The container prints one line per sample and then `Test passed`:

```text
Device: cuda
Weights: /app/weights/driver.pt
Example: /app/example (3 samples)
[sample_0000] predicted (1, 30, 2) | endpoint: x=7.83 m, y=-0.72 m | plot: /app/plots/sample_0000_predictions.png
[sample_0100] predicted (1, 30, 2) | endpoint: x=15.28 m, y=1.26 m | plot: /app/plots/sample_0100_predictions.png
[sample_0200] predicted (1, 30, 2) | endpoint: x=34.44 m, y=-6.08 m | plot: /app/plots/sample_0200_predictions.png
Test passed. Plots saved to /app/plots
```

Exact endpoint values can differ slightly with hardware, PyTorch version, and floating-point behavior. The command exits non-zero if any check fails.

Three plots are written to the mounted host directory:

```text
plots/
├── sample_0000_predictions.png
├── sample_0100_predictions.png
└── sample_0200_predictions.png
```

Each plot shows the front-camera image on the left and the predicted trajectory on the right. Both axes use the same scale, so 1 m forward and 1 m laterally occupy the same distance.

### 5. Run the CVAE test (optional)

The same image contains the CVAE. Pass its script explicitly:

```bash
docker run --rm --gpus all \
  -v "$PWD:/app" \
  driver-inference:latest python models/CVAE.py
```

The CVAE samples 64 trajectories per image. It writes its plots to `plots/cvae/`, so the `Driver` plots stay untouched:

```text
Device: cuda
Weights: /app/weights/CVAE.pt
Example: /app/example (3 samples)
[sample_0000] predicted (64, 30, 2) | endpoint: x=1.61±0.02 m, y=-0.02±0.02 m | plot: /app/plots/cvae/sample_0000_predictions.png
[sample_0100] predicted (64, 30, 2) | endpoint: x=19.03±0.01 m, y=0.70±0.01 m | plot: /app/plots/cvae/sample_0100_predictions.png
[sample_0200] predicted (64, 30, 2) | endpoint: x=31.74±0.01 m, y=-7.24±0.02 m | plot: /app/plots/cvae/sample_0200_predictions.png
Test passed. Plots saved to /app/plots/cvae
```

---

## Example predictions

### Driver

These are the plots produced by the `Driver` test for the three samples.

**`sample_0000` — nearly stopped scene:**

![sample_0000 predicted trajectory](plots/sample_0000_predictions.png)

**`sample_0100` — moving scene:**

![sample_0100 predicted trajectory](plots/sample_0100_predictions.png)

**`sample_0200` — rural road with a right-hand bend:**

![sample_0200 predicted trajectory](plots/sample_0200_predictions.png)

The prediction for `sample_0200` covers 34.44 m in 3 s (about 41 km/h) and drifts 6.08 m to the right, following the bend visible in the camera image.

### CVAE

The CVAE samples 64 trajectories and draws all of them (thin blue lines) with the mean in black. Example for `sample_0200`:

![sample_0200 CVAE predictions](plots/cvae/sample_0200_predictions.png)

All three CVAE plots are in `plots/cvae/`.

---

## What the tests do

For each sample, `models/driver.py`:

1. Loads `front_left.png`.
2. Resizes the shorter side to 256 pixels and center-crops it to 256×256, matching training.
3. Runs the image through the ResNet-18 tokenizer and the transformer decoder.
4. Predicts 30 future steps, each step a 2D delta.
5. Converts the deltas to meters with `cumsum(delta * scale)`, where `scale` is read from the checkpoint (`1.0` for the shipped checkpoint).
6. Verifies:
   - the output shape is `(1, 30, 2)`,
   - all values are finite,
   - the endpoint is forward (`x > 0`).
7. Saves a two-panel PNG with the camera image and the trajectory.

`models/CVAE.py` uses the same image preprocessing, then:

1. Encodes the image and samples a latent vector from the prior for each of 64 trajectories.
2. Decodes 30 steps × 2D deltas per trajectory and integrates them with `cumsum(delta * 10.0)`, the scale used by the CVAE checkpoint.
3. Verifies the output shape `(64, 30, 2)`, finiteness, a forward mean endpoint, and a non-zero spread across the samples.
4. Saves the image and all 64 trajectories to `plots/cvae/`.

The camera image is the only per-sample input used by either model. Only `front_left.png` is read from each sample directory; any other files are ignored.

In the `Driver` plot, the blue line is the predicted trajectory, with a dot for each of the 30 future steps. In the CVAE plot, the thin blue lines are the 64 sampled trajectories and the black line is their mean. The red star is the vehicle origin. Axes are in meters: `x` forward, `y` left.

---

## Training

`train.py` trains the deterministic `Driver` model (`models/driver.py`) on `DatasetE2E` (`dataset.py`) with an L1 loss. The current front-camera frame is the only model input, and the target is the dataset's per-step displacement in meters, i.e. 30 × 2D deltas over the 3-second horizon (10 Hz). `--scale` sets the normalization used by the dataset and stored in the checkpoint; the shipped checkpoint was trained with `--scale 1.0`, so its targets are in metres and inference does not rescale.

`dataset.py` needs `tqdm`, which is installed from `requirements.txt`. The dataset itself is not part of the image; mount it when training.

The CVAE is loaded from `weights/CVAE.pt` for inference. A from-scratch CVAE training script is not included yet; `train_cvae_waymo.py` fine-tunes the pretrained model on Waymo (see below).

On the host:

```bash
python train.py --data-root /path/to/training_dataset --epochs 50 --batch-size 16
```

In the container, mount the repository (so the code and `weights/` are the host's) and the dataset read-only:

```bash
docker run --rm --gpus all \
  -v "$PWD:/app" \
  -v /path/to/training_dataset:/data:ro \
  driver-inference:latest \
  python train.py --data-root /data --epochs 50
```

The checkpoint is written to the host's `weights/driver.pt`. The container user is UID 1000, so the host directory must be writable by that user (see Troubleshooting).

Training with `--no-pretrained` avoids downloading ImageNet weights. The checkpoint stores the model state dict, the `model_kwargs` needed to rebuild the model, and the `scale`; `pretrained` is saved as `False` because the backbone weights are already in the state dict. `models/driver.py` rebuilds the model from those kwargs, so inference always matches the trained configuration. The shipped `weights/driver.pt` is the best epoch from this script.

To rerun the inference test in the container explicitly:

```bash
docker run --rm -v "$PWD:/app" driver-inference:latest python models/driver.py
```

### Waymo fine-tuning

`train_waymo.py` fine-tunes the pretrained `weights/driver.pt` on the Waymo dataset (`dataset_waymo.py`) with the same L1 loss. The architecture, prediction horizon (`input_len`), and target scale are read from the checkpoint, so the fine-tuned model is saved in the same format and can be tested with `models/driver.py`.

Waymo scenes follow this layout:

```text
waymoE2E/
├── training_000/
│   └── scene_000/
│       ├── cameras/
│       │   ├── FRONT.jpg
│       │   └── ... (FRONT_LEFT, ..., REAR_RIGHT)
│       ├── past_trajectory.npy
│       ├── future_trajectory.npy
│       └── metadata.json        # optional
└── val_000/
    └── scene_000/...
```

The loader uses the official `training_*` and `val_*` splits. Only the `FRONT` camera is read (`--camera` selects another one); trajectories are in metres and are converted to per-step deltas divided by the checkpoint's scale (`1.0`). Trajectories shorter than the 30-step horizon are padded by repeating the last displacement (constant-velocity extrapolation), and longer ones are truncated.

On the host:

```bash
python train_waymo.py \
  --data-root /path/to/waymoE2E \
  --init weights/driver.pt \
  --output weights/driver_waymo.pt \
  --epochs 10 --batch-size 8 --lr 1e-4
```

The defaults are set up for fine-tuning: 10 epochs, batch size 8, learning rate `1e-4`, and the official `training`/`val` splits. `--max-samples` limits each split for quick experiments, and `--val-split ""` disables validation. The best validation checkpoint is written to `weights/driver_waymo.pt`. Set `WAYMO_DATA_ROOT` instead of `--data-root` if the dataset location is fixed.

In the container, mount the repository and the dataset read-only:

```bash
docker run --rm --gpus all \
  -v "$PWD:/app" \
  -v /path/to/waymoE2E:/data:ro \
  driver-inference:latest \
  python train_waymo.py --data-root /data --epochs 10
```

Test the fine-tuned checkpoint on the example frames, keeping the pretrained plots untouched:

```bash
python models/driver.py \
  --weights weights/driver_waymo.pt \
  --output-dir plots/waymo
```

`--weights` and `--output-dir` also work in the container, e.g. `docker run --rm -v "$PWD:/app" driver-inference:latest python models/driver.py --weights weights/driver_waymo.pt --output-dir plots/waymo`.

### CVAE fine-tuning

`train_cvae_waymo.py` fine-tunes the pretrained `weights/CVAE.pt` on the same Waymo dataset. The architecture (`--hidden-dim`, `--latent-dim`, `--input-dim`, `--input-len`) defaults to the shipped checkpoint, the training loss is the same ELBO used for pretraining (MSE reconstruction plus weighted KL, `--beta`), and the targets are normalized by `--scale` (`10.0`, the CVAE's inference scale). Other scale values print a warning, because `models/CVAE.py` integrates with `10.0`.

Image preprocessing matters here: the CVAE was trained and tested with "resize the short side to 256, then center-pad", not the Driver's bottom crop. `dataset_waymo.py` exposes both through `preprocessing`, and `train_cvae_waymo.py` uses `"resize_short_side"`, which matches `models/CVAE.py`'s preprocessing exactly.

On the host:

```bash
python train_cvae_waymo.py \
  --data-root /path/to/waymoE2E \
  --init weights/CVAE.pt \
  --output weights/CVAE_waymo.pt \
  --epochs 10 --batch-size 8 --lr 1e-4
```

The best validation checkpoint is written to `weights/CVAE_waymo.pt` as a plain `state_dict`, like the pretrained file. Test it on the example frames, keeping the pretrained plots untouched:

```bash
python models/CVAE.py \
  --weights weights/CVAE_waymo.pt \
  --output-dir plots/cvae_waymo
```

In the container, mount the repository and the dataset read-only, e.g. `docker run --rm --gpus all -v "$PWD:/app" -v /path/to/waymoE2E:/data:ro driver-inference:latest python train_cvae_waymo.py --data-root /data --epochs 10`.

---

## Models and checkpoints

### Driver

| Item | Value |
|---|---|
| Model | Deterministic `Driver` (ResNet-18 + transformer decoder) |
| Input | One `front_left.png` image, RGB 256×256 |
| Output | 30 steps × 2D per-step deltas |
| Trajectories per image | 1 (deterministic) |
| `hidden_dim` | 32 |
| `num_heads` | 4 |
| `num_layers` | 3 |
| `input_dim` | 2 |
| `input_len` | 30 |
| `img_size` | 256 |
| `pretrained` | `False` |
| Delta scale | 1.0, so the deltas are in meters |
| Weights | `weights/driver.pt` (~44 MB) |

Architecture outline:

- A ResNet-18 backbone tokenizes the image. It is constructed without pretrained weights, matching the checkpoint.
- A learned query token per future step forms a 30-token trajectory sequence.
- A stack of transformer decoder layers cross-attends the trajectory tokens to the image tokens.
- A LayerNorm + linear head outputs the 2D delta for each step.
- Inference integrates the deltas with `cumsum`; `main()` reads the architecture and the scale from the checkpoint's `model_kwargs`, so the inference code automatically matches the trained configuration.
- A trajectory tokenizer (`enc_n`, a `VectorTokenizer`) is defined for checkpoint compatibility but is not used by the forward pass.

### CVAE

| Item | Value |
|---|---|
| Model | Single-frame conditional VAE (`CVAE`) |
| Conditioning input | One `front_left.png` image, RGB 256×256 |
| Output | 30 steps × 2D per-step deltas |
| Sampled trajectories per image | 64 |
| `hidden_dim` | 32 |
| `latent_dim` | 64 |
| `input_dim` | 2 |
| `input_len` | 30 |
| `img_size` | 256 |
| `pretrained` | `False` |
| Delta scale | 10.0, applied when integrating the deltas |
| Weights | `weights/CVAE.pt` (~43 MB) |

Architecture outline:

- A ResNet-18 backbone tokenizes the image. It is constructed without pretrained weights, matching the checkpoint.
- Image tokens condition a transformer encoder/decoder through cross-attention.
- During generation, the image is passed through the prior head `pri(c)` to produce the latent distribution; the decoder consumes the sampled latent and the image tokens.
- The trajectory vector tokenizer and posterior encoder are part of the model definition but are not used for generation.

The configuration in `main()` is matched to the checkpoint. Changing `hidden_dim`, `input_dim`, `input_len`, `img_size`, or `latent_dim` makes `load_state_dict` fail.

---

## Front camera

Both models consume one image from the vehicle's front camera (`front_left`), an e-con Systems AR0233-based GMSL module. The figures below are the module's published sensor and lens specifications.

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
driver-inference/
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── LICENSE
├── README.md
├── dataset.py
├── dataset_waymo.py
├── train.py
├── train_cvae_waymo.py
├── train_waymo.py
├── models/
│   ├── CVAE.py
│   └── driver.py
├── weights/
│   ├── CVAE.pt
│   └── driver.pt
├── example/
│   ├── sample_0000/
│   │   └── front_left.png
│   ├── sample_0100/
│   │   └── front_left.png
│   └── sample_0200/
│       └── front_left.png
└── plots/          # created by the tests
    ├── sample_0000_predictions.png
    ├── sample_0100_predictions.png
    ├── sample_0200_predictions.png
    └── cvae/
        ├── sample_0000_predictions.png
        ├── sample_0100_predictions.png
        └── sample_0200_predictions.png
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
  driver-inference:latest
```

### Missing weights or samples

The tests raise `FileNotFoundError` if a checkpoint or a sample's `front_left.png` is missing. Confirm the paths shown in the Quick start section. These assets must be present in the mounted repository. The same error for `models/driver.py` or `models/CVAE.py` itself means the repository was not mounted at `/app` (the `-v "$PWD:/app"` flag is missing).

### The build is slow

The base image contains CUDA, cuDNN, and PyTorch and is several gigabytes. The first build is dominated by that download. Subsequent builds reuse the cached layers.

### Inspecting a failed run

Run the container without `--rm` to keep it, then inspect the logs and files:

```bash
docker run --name driver-inference-test --gpus all \
  -v "$PWD:/app" \
  driver-inference:latest

docker logs driver-inference-test
docker rm driver-inference-test
```

---

## Notes and limitations

- The `Driver` model is deterministic: it predicts a single trajectory, so there is no multimodal sampling and the same input always produces the same output. The predicted speed still differs strongly across the samples (a nearly stopped scene, an urban cruise at about 16 km/h, and a fast bend at about 40 km/h).
- The `CVAE` samples 64 trajectories from a prior. Their spread is small (typically a few centimetres at the endpoint), so it behaves almost deterministically for these inputs.
- Predictions from either model are in the vehicle frame at the current frame: `x` forward, `y` left, in meters, over 30 future steps.
- Both models expect the same preprocessing used during training: shorter side resized to 256, then center-cropped to 256×256. Example images are 464×256, so the crop removes 104 pixels from each side and keeps the central 78° of the horizontal field of view.
- The dataset used to train the shipped checkpoint is not included, nor is the Waymo dataset used for fine-tuning. `dataset_waymo.py` expects the layout documented in the fine-tuning section.

---

## License

Released under the [MIT License](LICENSE). You are free to use, modify, and redistribute this repository, including the model definition, the checkpoint, and the example samples, with attribution and without warranty.

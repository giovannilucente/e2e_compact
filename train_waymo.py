"""Fine-tune the pretrained Driver model on the Waymo dataset.

The model is initialised from an existing Driver checkpoint (default
``weights/driver.pt``) and trained on the official Waymo ``training`` and
``val`` splits. Only the front camera is loaded. The prediction horizon and
the target scale are taken from the checkpoint, so the fine-tuned model is
saved with the same ``model_kwargs`` format and can be tested with
``models/driver.py`` unchanged.

Waymo trajectories are shorter than the pretrained horizon in some scenes;
the loader pads them by repeating the last displacement (constant-velocity
extrapolation) so every target has ``input_len`` steps.
"""

import argparse
import os
import random
from pathlib import Path
from tqdm import tqdm

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_waymo import ALL_CAMERAS, DatasetE2E
from models.driver import Driver

_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = os.environ.get(
    "WAYMO_DATA_ROOT",
    str((_REPO_ROOT / "../mnt/nfs-share/AI_Datasets/_unzipped/waymoE2E").resolve()),
)

# The Driver only uses the future trajectory; the past is loaded by the
# dataset but ignored by the model.
PAST_POINTS = 20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="Waymo dataset root (or set WAYMO_DATA_ROOT)")
    parser.add_argument("--init", default="weights/driver.pt",
                        help="pretrained Driver checkpoint to fine-tune")
    parser.add_argument("--output", default="weights/driver_waymo.pt",
                        help="checkpoint path for the best fine-tuned model")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="fine-tuning learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--train-split", default="training",
                        help="dataset split name used for training")
    parser.add_argument("--val-split", default="val",
                        help="dataset split name used for validation ('' disables)")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="limit each split (0 = use all samples)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--camera", default="FRONT", choices=ALL_CAMERAS,
                        help="camera used as model input")
    parser.add_argument("--image-size", type=int, default=256,
                        help="must match the pretrained preprocessing")
    parser.add_argument("--scale", type=float, default=None,
                        help="target normalization (metres / scale); "
                             "default: the value stored in the checkpoint")

    return parser.parse_args()


def load_init_checkpoint(path, device):
    """Build a Driver from a checkpoint's kwargs and load its weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing initial checkpoint: {path}\n"
            f"Train one with train.py or pass --init."
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kwargs = dict(checkpoint["model_kwargs"])
    kwargs["pretrained"] = False

    model = Driver(**kwargs)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    print(f"Init:      {path} (epoch {checkpoint.get('epoch')}, "
          f"loss {checkpoint.get('loss')})")
    return model, kwargs


def build_loaders(args, future_len, scale):
    def make_dataset(split):
        return DatasetE2E(
            root_dir=args.data_root,
            split=split,
            future_traj_points=future_len,
            past_traj_points=PAST_POINTS,
            img_size=args.image_size,
            scale=scale,
            max_samples=args.max_samples or None,
            camera_names=[args.camera],
        )

    train_set = make_dataset(args.train_split)

    val_set = None
    if args.val_split:
        try:
            val_set = make_dataset(args.val_split)
        except ValueError as exc:
            print(f"Warning: {exc}; training without validation")

    pin_memory = torch.device(args.device).type == "cuda"

    def make_loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )

    val_loader = None if val_set is None else make_loader(val_set, False)
    return train_set, make_loader(train_set, True), val_loader


def front_frame(batch, device):
    """Return the configured camera frame: (B, 3, H, W).

    Dataset images have shape (B, num_cameras, 3, H, W); camera index 0 is
    the single camera requested when the dataset was built.
    """
    return batch["images"][:, 0].to(device, non_blocking=True)


def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_abs, total_elems = 0.0, 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch}",
        leave=True,
        dynamic_ncols=True,
    )

    for batch in progress_bar:
        images = front_frame(batch, device)
        targets = batch["future_trajectory"].to(device, non_blocking=True)

        predictions = model(images)
        abs_error = (predictions - targets).abs()
        loss = abs_error.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_abs += abs_error.detach().sum().item()
        total_elems += abs_error.numel()

        avg_loss = total_abs / max(total_elems, 1)
        progress_bar.set_postfix(
            loss=f"{loss.item():.5f}",
            avg_loss=f"{avg_loss:.5f}"
        )

    return total_abs / max(total_elems, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_abs, total_elems = 0.0, 0

    for batch in loader:
        images = front_frame(batch, device)
        targets = batch["future_trajectory"].to(device, non_blocking=True)
        abs_error = (model(images) - targets).abs()
        total_abs += abs_error.sum().item()
        total_elems += abs_error.numel()

    return total_abs / max(total_elems, 1)


def save_checkpoint(path, model, model_kwargs, epoch, loss, init_path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_kwargs = dict(model_kwargs)
    checkpoint_kwargs["pretrained"] = False

    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": checkpoint_kwargs,
            "epoch": epoch,
            "loss": loss,
            "init": str(init_path),
        },
        path,
    )


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    print(f"Device:    {device}")
    print(f"Data root: {args.data_root}")

    model, model_kwargs = load_init_checkpoint(args.init, device)
    future_len = int(model_kwargs["input_len"])

    checkpoint_scale = float(model_kwargs.get("scale", model.scale))
    scale = checkpoint_scale if args.scale is None else args.scale
    if args.scale is not None and scale != checkpoint_scale:
        print(f"Warning: training with scale {scale} while the checkpoint used "
              f"{checkpoint_scale}; fine-tuning will adapt the model.")
    model_kwargs["scale"] = scale

    print(f"Horizon:   {future_len} steps, scale {scale}, camera {args.camera}")

    train_set, train_loader, val_loader = build_loaders(args, future_len, scale)
    print(f"Dataset:   {len(train_set)} train, "
          f"{0 if val_loader is None else len(val_loader.dataset)} val")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model:     Driver, {num_params / 1e6:.2f}M parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)

        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device)
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train L1={train_loss:.5f} ({train_loss * scale:.3f} m) | "
                f"val L1={val_loss:.5f} ({val_loss * scale:.3f} m)"
            )
            score = val_loss
        else:
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train L1={train_loss:.5f} ({train_loss * scale:.3f} m)"
            )
            score = train_loss

        if score < best_loss:
            best_loss = score
            save_checkpoint(
                args.output, model, model_kwargs, epoch, score, args.init
            )
            print(f"  saved best checkpoint to {args.output}")

    print(f"Done. Best {'val' if val_loader is not None else 'train'} L1: "
          f"{best_loss:.5f}")


if __name__ == "__main__":
    main()

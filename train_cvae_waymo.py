"""Fine-tune the pretrained CVAE model on the Waymo dataset.

The model is initialised from an existing CVAE checkpoint (default
``weights/CVAE.pt``) and trained on the official Waymo ``training`` and
``val`` splits. Only the front camera is used. Images are resized by their
short side and center-padded, and targets are normalized by ``scale``
(metres / scale), matching the pretrained checkpoint's preprocessing.

The fine-tuned checkpoint is a plain ``state_dict``, like the pretrained
one, so ``models/CVAE.py`` can load it without changes.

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
from models.CVAE import CVAE, SCALE as CVAE_SCALE, reconstruction_kld

_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = os.environ.get(
    "WAYMO_DATA_ROOT",
    str((_REPO_ROOT / "../mnt/nfs-share/AI_Datasets/_unzipped/waymoE2E").resolve()),
)

# The CVAE only uses the future trajectory; the past is loaded by the
# dataset but ignored by the model.
PAST_POINTS = 20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="Waymo dataset root (or set WAYMO_DATA_ROOT)")
    parser.add_argument("--init", default="weights/CVAE.pt",
                        help="pretrained CVAE checkpoint to fine-tune")
    parser.add_argument("--output", default="weights/CVAE_waymo.pt",
                        help="state_dict path for the best fine-tuned model")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="fine-tuning learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="weight of the KL term in the ELBO loss")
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
    parser.add_argument("--scale", type=float, default=CVAE_SCALE,
                        help="target normalization (metres / scale); the "
                             "pretrained CVAE uses 10.0")

    # Architecture; defaults match the shipped weights/CVAE.pt.
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--input-dim", type=int, default=2,
                        help="trajectory dimensions (x, y)")
    parser.add_argument("--input-len", type=int, default=30,
                        help="prediction horizon in steps")

    return parser.parse_args()


def load_init_checkpoint(path, device, model_kwargs):
    """Build a CVAE from a checkpoint and load its weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing initial checkpoint: {path}\n"
            f"Place the pretrained CVAE state_dict there or pass --init."
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
        print(f"Init:      {path} (epoch {checkpoint.get('epoch')}, "
              f"loss {checkpoint.get('loss')})")
    else:
        state_dict = checkpoint
        print(f"Init:      {path}")

    model = CVAE(**model_kwargs)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def build_loaders(args, model_kwargs):
    def make_dataset(split):
        return DatasetE2E(
            root_dir=args.data_root,
            split=split,
            future_traj_points=model_kwargs["input_len"],
            past_traj_points=PAST_POINTS,
            img_size=model_kwargs["img_size"],
            scale=args.scale,
            max_samples=args.max_samples or None,
            camera_names=[args.camera],
            preprocessing="resize_short_side",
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


def train_one_epoch(model, loader, optimizer, device, epoch, beta, scale):
    model.train()
    total_loss, total_l1, total_batches = 0.0, 0.0, 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch}",
        leave=True,
        dynamic_ncols=True,
    )

    for batch in progress_bar:
        images = front_frame(batch, device)
        targets = batch["future_trajectory"].to(device, non_blocking=True)

        recon, kl_values = model(targets, images)
        loss, recon_loss, kl_loss = reconstruction_kld(
            recon, targets, kl_values, beta=beta
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        l1 = (recon.detach() - targets).abs().mean()
        total_loss += loss.item()
        total_l1 += l1.item()
        total_batches += 1

        progress_bar.set_postfix(
            loss=f"{loss.item():.5f}",
            recon=f"{recon_loss.item():.5f}",
            kl=f"{kl_loss.item():.2f}",
            l1_m=f"{l1.item() * scale:.3f}",
        )

    num_batches = max(total_batches, 1)
    return total_loss / num_batches, (total_l1 / num_batches) * scale


@torch.no_grad()
def evaluate(model, loader, device, beta, scale):
    model.eval()
    total_loss, total_l1, total_batches = 0.0, 0.0, 0

    for batch in loader:
        images = front_frame(batch, device)
        targets = batch["future_trajectory"].to(device, non_blocking=True)

        recon, kl_values = model(targets, images)
        loss, _, _ = reconstruction_kld(recon, targets, kl_values, beta=beta)
        l1 = (recon - targets).abs().mean()

        total_loss += loss.item()
        total_l1 += l1.item()
        total_batches += 1

    num_batches = max(total_batches, 1)
    return total_loss / num_batches, (total_l1 / num_batches) * scale


def save_checkpoint(path, model):
    """Save the state_dict only, so models/CVAE.py loads it directly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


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

    model_kwargs = {
        "hidden_dim": args.hidden_dim,
        "input_dim": args.input_dim,
        "input_len": args.input_len,
        "img_size": args.image_size,
        "latent_dim": args.latent_dim,
        "pretrained": False,
    }
    model = load_init_checkpoint(args.init, device, model_kwargs)

    if args.scale != CVAE_SCALE:
        print(f"Warning: training with scale {args.scale} while "
              f"models/CVAE.py integrates with {CVAE_SCALE}; the fine-tuned "
              f"checkpoint will not be directly compatible with that test.")

    print(f"Horizon:   {model_kwargs['input_len']} steps, scale {args.scale}, "
          f"camera {args.camera}")

    train_set, train_loader, val_loader = build_loaders(args, model_kwargs)
    print(f"Dataset:   {len(train_set)} train, "
          f"{0 if val_loader is None else len(val_loader.dataset)} val")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model:     CVAE, {num_params / 1e6:.2f}M parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_l1 = train_one_epoch(
            model, train_loader, optimizer, device, epoch, args.beta, args.scale
        )

        if val_loader is not None:
            val_loss, val_l1 = evaluate(
                model, val_loader, device, args.beta, args.scale
            )
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train loss={train_loss:.5f} (L1 {train_l1:.3f} m) | "
                f"val loss={val_loss:.5f} (L1 {val_l1:.3f} m)"
            )
            score = val_loss
        else:
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train loss={train_loss:.5f} (L1 {train_l1:.3f} m)"
            )
            score = train_loss

        if score < best_loss:
            best_loss = score
            save_checkpoint(args.output, model)
            print(f"  saved best checkpoint to {args.output}")

    print(f"Done. Best {'val' if val_loader is not None else 'train'} "
          f"loss: {best_loss:.5f}")


if __name__ == "__main__":
    main()

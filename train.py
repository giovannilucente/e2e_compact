"""Train the Driver trajectory model with an L1 loss.

The model receives one front-camera frame and predicts a sequence of 2D
per-step displacements in the same normalized units as the dataset
(metres / scale).
"""

import argparse
import os
import random
from pathlib import Path
from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms

from dataset import DatasetE2E
from models.driver import Driver

_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = os.environ.get(
    "E2E_DATA_ROOT",
    str((_REPO_ROOT / "../mnt/nfs-share/AI_Datasets/_unzipped/L2D/training_dataset").resolve()),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="dataset root (or set E2E_DATA_ROOT)")
    parser.add_argument("--output", default="weights/driver.pt",
                        help="checkpoint path for the best model")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="fraction of samples used for validation (0 disables)")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="limit the dataset size (0 = use all samples)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=50,
                        help="print the running loss every N steps (0 disables)")

    # Dataset / model configuration. These must match at training time.
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--traj-len", type=int, default=30)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--history", type=int, default=1,
                        help="dataset history; only the current frame is used")

    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--v-max", type=float, default=15.0)
    parser.add_argument("--k-max", type=float, default=0.2)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="do not load ImageNet weights for the ResNet-18 backbone")

    return parser.parse_args()


def build_loaders(args):
    transform = transforms.Compose([
        transforms.Resize(args.image_size),        # shorter side -> image_size
        transforms.CenterCrop(args.image_size),    # centre crop/pad to image_size^2
        transforms.ToTensor(),
    ])

    dataset = DatasetE2E(
        root_dir=args.data_root,
        transform=transform,
        num_future_samples=args.traj_len,
        history=args.history,
        scale=args.scale,
    )

    if args.max_samples > 0:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))

    if args.val_split > 0:
        val_size = int(len(dataset) * args.val_split)
        train_size = len(dataset) - val_size
        if val_size == 0:
            raise ValueError("Validation split is too small for this dataset")
        generator = torch.Generator().manual_seed(args.seed)
        train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
    else:
        train_set, val_set = dataset, None

    pin_memory = torch.device(args.device).type == "cuda"
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )

    return dataset, train_loader, val_loader


def front_frame(batch, device):
    """Return the current front-camera frame: (B, 3, H, W).

    Dataset images have shape (B, history, num_cameras, 3, H, W) and camera
    index 0 is ``front_left``.
    """
    return batch["images"][:, -1, 0].to(device, non_blocking=True)


def train_one_epoch(model, loader, optimizer, device, epoch, log_every):
    model.train()
    total_abs, total_elems = 0.0, 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch}",
        leave=True,
        dynamic_ncols=True,
    )

    for step, batch in enumerate(progress_bar, 1):
        images = front_frame(batch, device)
        targets = batch["trajectory"].to(device, non_blocking=True)

        predictions = model(images)
        abs_error = (predictions - targets).abs()
        loss = abs_error.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_abs += abs_error.detach().sum().item()
        total_elems += abs_error.numel()

        # Running average L1 loss across all processed elements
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
        targets = batch["trajectory"].to(device, non_blocking=True)
        abs_error = (model(images) - targets).abs()
        total_abs += abs_error.sum().item()
        total_elems += abs_error.numel()

    return total_abs / max(total_elems, 1)


def model_kwargs(args):
    return {
        "hidden_dim": args.hidden_dim,
        "input_dim": 2,
        "input_len": args.traj_len,
        "num_frames": 1,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "pretrained": not args.no_pretrained,
        "dt": args.dt,
        "v_max": args.v_max,
        "k_max": args.k_max,
        "scale": args.scale,
    }


def save_checkpoint(path, model, args, epoch, loss):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # The state dict already holds the backbone weights, so reloading the
    # checkpoint should not download ImageNet weights again.
    checkpoint_kwargs = model_kwargs(args)
    checkpoint_kwargs["pretrained"] = False

    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": checkpoint_kwargs,
            "epoch": epoch,
            "loss": loss,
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

    dataset, train_loader, val_loader = build_loaders(args)
    print(f"Dataset:   {len(dataset)} samples "
          f"({len(train_loader.dataset)} train, "
          f"{0 if val_loader is None else len(val_loader.dataset)} val)")

    model = Driver(**model_kwargs(args)).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model:     Driver, {num_params / 1e6:.2f}M parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, epoch, args.log_every
        )

        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device)
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train L1={train_loss:.5f} ({train_loss * args.scale:.3f} m) | "
                f"val L1={val_loss:.5f} ({val_loss * args.scale:.3f} m)"
            )
            score = val_loss
        else:
            val_loss = None
            print(
                f"epoch {epoch:03d}/{args.epochs} | "
                f"train L1={train_loss:.5f} ({train_loss * args.scale:.3f} m)"
            )
            score = train_loss

        if score < best_loss:
            best_loss = score
            save_checkpoint(args.output, model, args, epoch, score)
            print(f"  saved best checkpoint to {args.output}")

    print(f"Done. Best {'val' if val_loader is not None else 'train'} L1: {best_loss:.5f}")


if __name__ == "__main__":
    main()

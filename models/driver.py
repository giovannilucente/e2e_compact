import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

class ResNetTokenizer(nn.Module):
    def __init__(self, hidden_dim=32, pretrained=True, max_frames=8):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.proj = nn.Linear(512, hidden_dim)
        self.pos_grid = nn.Parameter(torch.randn(1, hidden_dim, 8, 8) * 0.02)
        self.frame_embed = nn.Parameter(torch.randn(1, max_frames, hidden_dim) * 0.02)
        self.hidden_dim, self.max_frames = hidden_dim, max_frames

    def forward(self, images):
        if images.ndim == 4:
            images = images.unsqueeze(1)
        B, Fm, C, H, W = images.shape
        feats = self.backbone(images.reshape(B * Fm, C, H, W))
        _, _, Hf, Wf = feats.shape
        tokens = self.proj(feats.flatten(2).transpose(1, 2))
        pos = F.interpolate(self.pos_grid, (Hf, Wf), mode="bilinear", align_corners=False)
        tokens = tokens + pos.flatten(2).transpose(1, 2)
        N = Hf * Wf
        tokens = tokens.reshape(B, Fm, N, self.hidden_dim)
        frame_pos = F.interpolate(
            self.frame_embed.transpose(1, 2), size=Fm, mode="linear", align_corners=False
        ).transpose(1, 2)
        return (tokens + frame_pos.unsqueeze(2)).reshape(B, Fm * N, self.hidden_dim)


class VectorTokenizer(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )

    def forward(self, x):
        return self.net(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=4, cross=False, mlp_ratio=4):
        super().__init__()
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        self.cross = cross

    def forward(self, x, context=None):
        q = self.norm_q(x)
        kv = self.norm_kv(context) if self.cross else q
        x = x + self.attn(q, kv, kv, need_weights=False)[0]
        return x + self.ffn(self.norm_ffn(x))


class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.visual = AttentionBlock(dim, num_heads, cross=True)
        self.navigation = AttentionBlock(dim, num_heads, cross=True)
        self.self_attn = AttentionBlock(dim, num_heads)

    def forward(self, q, visual, navigation):
        return self.self_attn(self.navigation(self.visual(q, visual), navigation))


class Driver(nn.Module):
    """Predict a future trajectory from a single front-camera frame.

    The only conditioning input is one RGB frame. The output is a sequence
    of 2D per-step displacements normalized by ``scale`` (metres / scale),
    the same convention as the dataset targets. ``scale`` is kept on the
    instance so inference can convert the deltas back to metres.
    """

    def __init__(self, hidden_dim=32, input_dim=2, input_len=30,
                 num_frames=1, num_heads=4, num_layers=3, pretrained=True, dt=0.1,
                 v_max=15.0, k_max=0.2, scale=10.0):
        super().__init__()
        self.enc_c = ResNetTokenizer(hidden_dim, pretrained, max_frames=num_frames)
        self.enc_n = VectorTokenizer(input_dim, hidden_dim)
        self.queries = nn.Parameter(torch.randn(1, input_len, hidden_dim) * 0.02)
        self.decoder = nn.ModuleList([
            DecoderLayer(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2))
        # ``dt``, ``v_max`` and ``k_max`` are unused by the linear head but
        # remain in the signature so saved ``model_kwargs`` keep loading.
        self.scale = scale

    def forward(self, images):
        """Forward pass.

        Args:
            images: (B, 3, H, W) single front-camera frame, or
                (B, 1, 3, H, W) for compatibility with the tokenizer.

        Returns:
            (B, input_len, 2) normalized per-step displacements.
        """
        visual = self.enc_c(images)
        q = self.queries.expand(images.shape[0], -1, -1)
        for layer in self.decoder:
            q = layer(q, visual, visual)
        trajectory = self.head(q)

        return trajectory               # (B, input_len, 2)


IMG_SIZE = 256


def load_transform(img_size=IMG_SIZE):
    """Preprocessing used during training: shorter side resized, centre crop."""
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize(img_size),        # shorter side -> img_size
        transforms.CenterCrop(img_size),    # centre crop to img_size x img_size
        transforms.ToTensor(),
    ])


def predict_trajectory(model, image, scale, device="cpu"):
    """Run the model on one front frame and convert the deltas to metres."""
    model.eval()
    with torch.no_grad():
        deltas = model(image.to(device))

    return torch.cumsum(deltas * scale, dim=1).cpu()


def save_prediction_plot(image, trajectory, output_path, sample_name):
    """Save the camera image next to the predicted trajectory."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = trajectory.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(image.permute(1, 2, 0).numpy())
    axes[0].set_title(f"{sample_name}: front camera")
    axes[0].axis("off")

    axes[1].plot(
        pred[:, 0],
        pred[:, 1],
        color="tab:blue",
        linewidth=2,
        marker="o",
        markersize=3,
        label="Prediction",
    )
    axes[1].scatter(0, 0, c="red", marker="*", s=120, label="Vehicle")

    x_min = min(0.0, float(pred[:, 0].min()))
    x_max = max(0.0, float(pred[:, 0].max()))
    y_min = min(0.0, float(pred[:, 1].min()))
    y_max = max(0.0, float(pred[:, 1].max()))

    # One span for both axes so that 1 m forward and 1 m laterally occupy
    # the same distance on screen.
    span = max(x_max - x_min, y_max - y_min)
    pad = max(0.5, 0.05 * span)
    center_x = 0.5 * (x_min + x_max)
    center_y = 0.5 * (y_min + y_max)
    half = 0.5 * span + pad

    axes[1].set_xlim(center_x - half, center_x + half)
    axes[1].set_ylim(center_y - half, center_y + half)
    axes[1].set_aspect("equal", adjustable="box")

    axes[1].set_xlabel("Forward [m]")
    axes[1].set_ylabel("Left [m]")
    axes[1].grid(True)
    axes[1].legend(loc="lower right")
    axes[1].set_title(f"{sample_name}: predicted trajectory")
    axes[1].text(
        0.02,
        0.98,
        f"endpoint: x={pred[-1, 0]:.2f} m\ny={pred[-1, 1]:.2f} m",
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run a trained Driver model on the example front-camera images.

    Loads ``weights/driver.pt`` by default, predicts one trajectory per
    sample, verifies the output, and saves a plot per sample under
    ``plots/``. Pass ``--weights`` to test a different checkpoint, e.g. the
    Waymo fine-tuned ``weights/driver_waymo.pt``.
    """
    import argparse
    from pathlib import Path
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(root / "weights" / "driver.pt"),
                        help="Driver checkpoint to test")
    parser.add_argument("--examples", default=str(root / "example"),
                        help="directory containing sample_*/front_left.png")
    parser.add_argument("--output-dir", default=str(root / "plots"),
                        help="directory for the prediction plots")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    example_dir = Path(args.examples)
    output_dir = Path(args.output_dir)

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights: {weights_path}")
    if not example_dir.is_dir():
        raise FileNotFoundError(f"Missing example: {example_dir}")

    samples = sorted(
        path for path in example_dir.iterdir()
        if path.is_dir() and path.name.startswith("sample_")
    )
    if not samples:
        raise RuntimeError(f"No samples found in {example_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    kwargs = dict(checkpoint["model_kwargs"])
    kwargs["pretrained"] = False

    model = Driver(**kwargs).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    scale = float(kwargs.get("scale", model.scale))
    transform = load_transform()
    expected_shape = (1, int(kwargs["input_len"]), 2)

    print(f"Weights: {weights_path}")
    print(f"Example: {example_dir} ({len(samples)} samples)")

    for sample_dir in samples:
        image_path = sample_dir / "front_left.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing front camera image: {image_path}")

        image = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)
        trajectory = predict_trajectory(model, image, scale, device)

        if tuple(trajectory.shape) != expected_shape:
            raise AssertionError(
                f"Unexpected output shape for {sample_dir.name}: "
                f"{tuple(trajectory.shape)} != {expected_shape}"
            )
        if not torch.isfinite(trajectory).all():
            raise AssertionError(f"Non-finite predictions for {sample_dir.name}")

        endpoint = trajectory[0, -1]
        if endpoint[0] <= 0:
            raise AssertionError(
                f"Non-forward endpoint for {sample_dir.name}: {endpoint}"
            )

        plot_path = output_dir / f"{sample_dir.name}_predictions.png"
        save_prediction_plot(image[0], trajectory[0], plot_path, sample_dir.name)

        print(
            f"[{sample_dir.name}] predicted {tuple(trajectory.shape)} | "
            f"endpoint: x={endpoint[0]:.2f} m, y={endpoint[1]:.2f} m | "
            f"plot: {plot_path}"
        )

    print(f"Test passed. Plots saved to {output_dir}")


if __name__ == "__main__":
    main()
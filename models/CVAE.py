from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import functional as TF


def reconstruction_kld(recon, target, kl_values, beta=1.0):
    
    recon_loss = F.mse_loss(recon, target)
    kl_weights = [0.4, 0.3, 0.2, 0.1]

    kl_loss = 0.0
    for kl, w in zip(kl_values, kl_weights):
        kl_loss += w * kl

    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss
    

def kl_gaussian(mu_q, logvar_q, mu_p, logvar_p):
    kl = 0.5 * (
        logvar_p - logvar_q +
        (torch.exp(logvar_q) + (mu_q - mu_p)**2) / torch.exp(logvar_p)
        - 1
    )

    # Sum over latent dimension (dim=1)
    kl = kl.sum(dim=1)
    
    return kl.mean()     


class ResNetTokenizer(nn.Module):
    def __init__(self, img_size=128, hidden_dim=64, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.feat_dim = 512
        self.hidden_dim = hidden_dim
        self.tokens_h = img_size // 32
        self.tokens_w = img_size // 32
        self.num_tokens = self.tokens_h * self.tokens_w  # e.g., 4 x 4 = 16

        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, hidden_dim))

        self.proj = nn.Linear(self.feat_dim, hidden_dim)

    def forward(self, x):
        B = x.size(0)

        feats = self.backbone(x)  # (B, 512, H', W')
        B, C, Hf, Wf = feats.shape  # should equal tokens_h × tokens_w

        tokens = feats.permute(0, 2, 3, 1).reshape(B, Hf * Wf, C)

        tokens = self.proj(tokens) + self.pos_embed

        return tokens


class VectorTokenizer(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, seq_len=8):
        super().__init__()
        self.seq_len=seq_len
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  
            nn.ReLU()
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.seq_len, hidden_dim))
        
    def forward(self, x):
        x = self.mlp(x)                             # (B, L, hidden_dim)
        x = x + self.pos_embed
        return x                                    # (B, L, hidden_dim)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, q, k, v):
        
        q = self.norm_q(q)
        k = self.norm_kv(k)
        v = self.norm_kv(v)
        h, _ = self.attn(q, k, v)
        x = q + h
        h = self.mlp(self.norm2(x))
        x = x + h

        return x
    

class Head(nn.Module):
    def __init__(self, hidden_dim, latent_dim):
        super().__init__()
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        # x: (B, seq_len, hidden_dim)
        x_pooled = x.mean(dim=1)  # (B, hidden_dim)
        mu = self.mu(x_pooled)          # (B, latent_dim)
        logvar = self.logvar(x_pooled)  # (B, latent_dim)
        logvar = torch.clamp(logvar, -10, 10)
        return mu, logvar


class LatentProjection(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, seq_len=8):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, seq_len),  
            nn.ReLU()
        )
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),  
            nn.ReLU()
        )
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, hidden_dim))
        
    def forward(self, x):
        x = self.proj(x)        # (B, seq_len)
        x = x.unsqueeze(-1)     # (B, seq_len, 1)
        x = self.mlp(x)         # (B, seq_len, hidden_dim)
        x = x + self.pos_embed
        return x


class EncoderLevel(nn.Module):
    def __init__(self, hidden_dim_in, hidden_dim_out):
        super().__init__()
        self.attn_c = TransformerBlock(hidden_dim_in) 
        self.proj = nn.Linear(hidden_dim_in, hidden_dim_out)

    def forward(self, x, c):
        h = self.attn_c(q=x, k=c, v=c)
        h = self.proj(h)
        return h


class FinalHead(nn.Module):
    def __init__(self, hidden_dim, output_dim, seq_len, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.01)
        self.attn_pool = nn.MultiheadAttention(embed_dim=hidden_dim, 
                                               num_heads=num_heads, 
                                               batch_first=True)
        self.proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        B, L, H = x.shape
        query = self.query.expand(B, -1, -1)                       # (B, 1, H)
        attn_out, _ = self.attn_pool(query=query, key=x, value=x)  # (B, 1, H)
        pooled = attn_out.squeeze(1)                               # (B, H)
        out = self.proj(pooled)                                    # (B, output_dim)
        return out


class DecoderLevel(nn.Module):
    def __init__(self, hidden_dim_in, hidden_dim_out, seq_len, output_dim=3):
        super().__init__()
        self.attn_c = TransformerBlock(hidden_dim_in) 
        self.proj = nn.Linear(hidden_dim_in, hidden_dim_out)
        self.final_head = FinalHead(hidden_dim_out, output_dim, seq_len)

    def forward(self, x, c):
        h = self.attn_c(q=x, k=c, v=c)
        h = self.proj(h)
        out = self.final_head(h)
        return out


class CVAE(nn.Module):
    def __init__(self, hidden_dim=32, input_dim=3, input_len=60, img_size=256, latent_dim=64, pretrained=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.patch_size = 16
        self.seq_len    = input_len

        # Conditioning image tokenizer
        self.cond_c = ResNetTokenizer(img_size=img_size, hidden_dim=hidden_dim, pretrained=pretrained)

        # Input tokenizer
        self.input_tokenizer = VectorTokenizer(input_dim=input_dim, hidden_dim=hidden_dim, seq_len=self.seq_len)

        # Encoder
        self.enc = EncoderLevel(hidden_dim, hidden_dim)      

        # Posterior head
        self.pos = Head(hidden_dim, latent_dim)    

        # Prior head
        self.pri = Head(hidden_dim, latent_dim) 

        # Latent Projection
        self.lat = LatentProjection(input_dim=latent_dim, hidden_dim=hidden_dim, seq_len=self.seq_len)

        # Decoder    
        self.dec =  DecoderLevel(hidden_dim, hidden_dim, output_dim=input_dim, seq_len=self.seq_len)    

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, c):

        c = self.cond_c(c)
        x = self.input_tokenizer(x)

        h = self.enc(x, c)
        
        mu, logvar = self.pos(h)
        mu_p, logvar_p = self.pri(c)
        z = self.reparameterize(mu, logvar)
        q = self.lat(z)
        out = self.dec(q, c)
        
        kl = kl_gaussian(mu, logvar, mu_p, logvar_p)
        
        return out, [kl, kl, kl, kl]

    #@torch.no_grad()
    def generate(self, c, batch=1, device="cpu"):
        c = c.to(device).expand(batch, -1, -1, -1)
        
        c = self.cond_c(c)
        mu, logvar = self.pri(c)
        z = self.reparameterize(mu, logvar) 
        q = self.lat(z)
        out = self.dec(q, c)

        return out


IMG_SIZE = 256
TRAJ_LEN = 30
SCALE = 10.0
NUM_PREDICTIONS = 64
EXAMPLE_NAME = "example"


def preprocess_front_image(image_path, img_size=IMG_SIZE):
    """Load a front-camera image, resize its short side, and center-pad it."""
    image = Image.open(image_path).convert("RGB")
    image = TF.resize(image, img_size)

    width, height = image.size
    pad_w = img_size - width
    pad_h = img_size - height
    left = pad_w // 2
    top = pad_h // 2

    image = TF.pad(image, [left, top, pad_w - left, pad_h - top], fill=0)
    return TF.to_tensor(image).unsqueeze(0)


def generate_trajectories(model, image, num_predictions=NUM_PREDICTIONS, device="cpu"):
    """Sample future trajectories and convert normalized deltas to meters."""
    model.eval()
    with torch.no_grad():
        trajectory = model.generate(image.to(device), batch=num_predictions, device=device)

    return torch.cumsum(trajectory * SCALE, dim=1).cpu()


def save_prediction_plot(image, trajectory, output_path, sample_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trajectories = trajectory.numpy()
    mean_trajectory = trajectories.mean(axis=0)
    endpoint_std = trajectories[:, -1].std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(image[0].permute(1, 2, 0).numpy())
    axes[0].set_title(f"{sample_name}: front camera")
    axes[0].axis("off")

    for predicted in trajectories:
        axes[1].plot(
            predicted[:, 0],
            predicted[:, 1],
            color="tab:blue",
            alpha=0.12,
            linewidth=1,
        )

    axes[1].plot(
        mean_trajectory[:, 0],
        mean_trajectory[:, 1],
        color="black",
        linewidth=2,
        label="Mean",
    )
    axes[1].scatter(0, 0, c="red", marker="*", s=120, label="Vehicle")

    x_min = min(0.0, trajectories[:, :, 0].min())
    x_max = max(0.0, trajectories[:, :, 0].max())
    y_min = min(0.0, trajectories[:, :, 1].min())
    y_max = max(0.0, trajectories[:, :, 1].max())

    # Use one span for both axes so that 1 m is the same length on screen
    # in the forward and lateral directions.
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
    axes[1].set_title(f"{trajectories.shape[0]} generated trajectories")
    axes[1].text(
        0.02,
        0.98,
        f"endpoint: x={mean_trajectory[-1, 0]:.2f}$\\pm${endpoint_std[0]:.2f} m\n"
        f"          y={mean_trajectory[-1, 1]:.2f}$\\pm${endpoint_std[1]:.2f} m",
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
    import argparse

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Test a trained CVAE model on the example front-camera images."
    )
    parser.add_argument("--weights", default=str(root / "weights" / "CVAE.pt"),
                        help="CVAE checkpoint to test")
    parser.add_argument("--examples", default=str(root / EXAMPLE_NAME),
                        help="directory containing sample_*/front_left.png")
    parser.add_argument("--output-dir", default=str(root / "plots" / "cvae"),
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
    print(f"Weights: {weights_path}")
    print(f"Example: {example_dir} ({len(samples)} samples)")

    model = CVAE(
        hidden_dim=32,
        input_dim=2,
        input_len=TRAJ_LEN,
        img_size=IMG_SIZE,
        latent_dim=64,
        pretrained=False,
    )
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    torch.manual_seed(0)
    expected_shape = (NUM_PREDICTIONS, TRAJ_LEN, 2)

    for sample_dir in samples:
        image_path = sample_dir / "front_left.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing front camera image: {image_path}")

        image = preprocess_front_image(image_path)
        trajectory = generate_trajectories(model, image, device=device)

        if tuple(trajectory.shape) != expected_shape:
            raise AssertionError(
                f"Unexpected output shape for {sample_dir.name}: "
                f"{tuple(trajectory.shape)} != {expected_shape}"
            )
        if not torch.isfinite(trajectory).all():
            raise AssertionError(f"Non-finite predictions for {sample_dir.name}")

        endpoint_mean = trajectory[:, -1].mean(dim=0)
        endpoint_std = trajectory[:, -1].std(dim=0)
        if endpoint_mean[0] <= 0:
            raise AssertionError(f"Non-forward endpoint for {sample_dir.name}: {endpoint_mean}")
        if endpoint_std.max() <= 0:
            raise AssertionError(f"All trajectories collapsed for {sample_dir.name}")

        output_path = output_dir / f"{sample_dir.name}_predictions.png"
        save_prediction_plot(image, trajectory, output_path, sample_dir.name)

        print(
            f"[{sample_dir.name}] predicted {tuple(trajectory.shape)} | "
            f"endpoint: x={endpoint_mean[0]:.2f}±{endpoint_std[0]:.2f} m, "
            f"y={endpoint_mean[1]:.2f}±{endpoint_std[1]:.2f} m | "
            f"plot: {output_path}"
        )

    print(f"Test passed. Plots saved to {output_dir}")


if __name__ == "__main__":
    main()
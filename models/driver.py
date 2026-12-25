import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

class KinematicDynamics(nn.Module):
    def __init__(self, dt=0.1, v_max=5.0, k_max=0.2, scale=10.0):
        super().__init__()
        self.dt = dt
        self.v_max = v_max
        self.k_max = k_max
        self.scale = scale

    def forward(self, u):
        raw_v, raw_k = u.unbind(dim=-1)

        v = self.v_max * torch.sigmoid(raw_v)
        k = self.k_max * torch.tanh(raw_k)

        B, T = v.shape

        x = u.new_zeros(B)
        y = u.new_zeros(B)
        yaw = u.new_zeros(B)

        positions = []

        for t in range(T):
            x = x + v[:, t] * torch.cos(yaw) * self.dt
            y = y + v[:, t] * torch.sin(yaw) * self.dt
            yaw = yaw + v[:, t] * k[:, t] * self.dt

            positions.append(torch.stack((x, y), dim=-1))

        positions = torch.stack(positions, dim=1)  # [B, T, 2]
        previous = torch.cat((u.new_zeros(B, 1, 2), positions[:, :-1]), dim=1)
        dxy = positions - previous

        # Normalize the per-step displacement the same way as the dataset
        # targets and the CVAE output (metres / scale).
        return dxy / self.scale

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

    The only conditioning input is one RGB frame, matching the CVAE.
    The output is a sequence of 2D per-step displacements normalized by
    ``scale`` (metres / scale), i.e. the same convention as the CVAE
    output and the dataset targets.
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
        self.dynamics = KinematicDynamics(dt=dt, v_max=v_max, k_max=k_max, scale=scale)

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
        raw_commands = self.head(q)
        trajectory = self.dynamics(raw_commands)

        return trajectory               # (B, input_len, 2)


def main():
    """Self-contained smoke test for the Driver model.

    Uses the example front-camera images when they are available, otherwise
    random frames. Checks the output shape, finiteness, forward motion and
    gradient flow, so it works without the training dataset.
    """
    from pathlib import Path
    from PIL import Image
    from torchvision import transforms

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    img_size = 256
    traj_len = 30
    model = Driver(
        hidden_dim=32,
        input_dim=2,
        input_len=traj_len,
        num_frames=1,
        num_heads=4,
        num_layers=3,
        pretrained=False,
        scale=10.0,
    ).to(device)

    transform = transforms.Compose([
        transforms.Resize(img_size),        # shorter side -> img_size
        transforms.CenterCrop(img_size),    # centre crop/pad to img_size x img_size
        transforms.ToTensor(),
    ])

    # models/driver.py -> repository root -> example/
    example_dir = Path(__file__).resolve().parents[1] / "example"
    image_paths = sorted(example_dir.glob("sample_*/front_left.png"))

    if image_paths:
        frames = torch.stack([
            transform(Image.open(path).convert("RGB")) for path in image_paths
        ]).to(device)
        source = f"{len(image_paths)} example front frames"
    else:
        frames = torch.randn(2, 3, img_size, img_size, device=device)
        source = "2 random frames (no example images found)"

    print(f"Input:  {source} {tuple(frames.shape)}")

    # Forward pass, plus the L1/backward path used by train.py.
    model.train()
    output = model(frames)

    print(f"Output: {tuple(output.shape)}")
    assert output.shape == (frames.shape[0], traj_len, 2), (
        f"Unexpected output shape: {tuple(output.shape)}"
    )
    assert torch.isfinite(output).all(), "Non-finite model output"
    assert (output[:, 0, 0] > 0).all(), "The first step should move forward"

    loss = F.l1_loss(output, torch.zeros_like(output))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "Bad gradients"

    print(f"L1 loss: {loss.item():.5f} | gradient tensors: {len(grads)}")
    print("Test passed!")


if __name__ == "__main__":
    main()
"""Waymo dataset loader for end-to-end trajectory prediction.

Expected layout under ``root_dir``::

    training_000/
        scene_000/
            cameras/
                FRONT.jpg
                FRONT_LEFT.jpg
                ...
            past_trajectory.npy
            future_trajectory.npy
            metadata.json       # optional, {"intent": "GO_STRAIGHT"}

``split`` selects the directories matching ``{split}_*/*``. Trajectory
files hold absolute positions in metres, relative to the current vehicle
frame; the loader converts them to per-step displacements (metres / scale).
"""

import os
import glob
import json

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

ALL_CAMERAS = [
    "FRONT",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "SIDE_LEFT",
    "SIDE_RIGHT",
    "REAR_LEFT",
    "REAR",
    "REAR_RIGHT",
]


class DatasetE2E(Dataset):
    def __init__(
        self,
        root_dir,
        split="training",
        future_traj_points=20,
        past_traj_points=20,
        img_size=256,
        scale=1.0,
        max_samples=None,
        camera_names=None,
        preprocessing="bottom_crop",
    ):
        self.root_dir = root_dir
        self.split = split
        self.future_traj_points = future_traj_points
        self.past_traj_points = past_traj_points
        self.img_size = img_size
        self.scale = scale
        self.preprocessing = preprocessing

        if preprocessing == "bottom_crop":
            # Used by the Driver: fill a square by cropping the bottom.
            self.transform = transforms.Compose([
                self.resize_and_crop_bottom,
                transforms.ToTensor(),
            ])
        elif preprocessing == "resize_short_side":
            # Used by the CVAE: resize the short side, then center-pad.
            self.transform = transforms.Compose([
                self.resize_short_side_and_pad,
                transforms.ToTensor(),
            ])
        else:
            raise ValueError(
                f"Unknown preprocessing '{preprocessing}'; choose from "
                f"'bottom_crop' or 'resize_short_side'"
            )

        if camera_names is None:
            camera_names = ALL_CAMERAS
        unknown = [name for name in camera_names if name not in ALL_CAMERAS]
        if unknown:
            raise ValueError(
                f"Unknown camera(s) {unknown}; choose from {ALL_CAMERAS}"
            )
        self.camera_names = list(camera_names)

        split_pattern = os.path.join(self.root_dir, f"{self.split}_*", "*")
        scene_dirs = sorted(glob.glob(split_pattern))

        self.samples = []

        for scene_dir in tqdm(scene_dirs, desc=f"Collecting {split} samples"):
            if max_samples is not None and len(self.samples) >= max_samples:
                break
            cameras_dir = os.path.join(scene_dir, "cameras")
            past_path = os.path.join(scene_dir, "past_trajectory.npy")
            future_path = os.path.join(scene_dir, "future_trajectory.npy")

            # Check that all required files exist
            if not os.path.isdir(cameras_dir):
                continue

            if not os.path.exists(past_path):
                continue

            if not os.path.exists(future_path):
                continue

            # Check that all cameras exist
            cameras_exist = all(
                os.path.exists(os.path.join(cameras_dir, f"{camera}.jpg"))
                for camera in self.camera_names
            )

            if not cameras_exist:
                continue

            self.samples.append(scene_dir)

        if len(self.samples) == 0:
            raise ValueError(
                f"No valid samples found in {self.root_dir} "
                f"for split '{self.split}'"
            )

        print(f"Found {len(self.samples)} valid {split} samples.")

    def __len__(self):
        return len(self.samples)
    
    def resize_and_crop_bottom(self, img):
        target = self.img_size
        w, h = img.size

        scale = max(target / w, target / h)

        new_w = round(w * scale)
        new_h = round(h * scale)

        img = img.resize(
            (new_w, new_h),
            Image.Resampling.BILINEAR
        )

        if new_w > target:
            left = (new_w - target) // 2
            img = img.crop((left, 0, left + target, new_h))

        if new_h > target:
            top = new_h - target
            img = img.crop((0, top, target, new_h))

        return img

    def resize_short_side_and_pad(self, img):
        """Resize the short side to ``img_size`` and center-pad to a square.

        This matches ``models/CVAE.py``'s inference preprocessing.
        """
        target = self.img_size
        img = transforms.functional.resize(img, target)
        w, h = img.size

        pad_w = target - w
        pad_h = target - h
        left = pad_w // 2
        top = pad_h // 2

        img = transforms.functional.pad(
            img,
            [left, top, pad_w - left, pad_h - top],
            fill=0,
        )

        return img

    def load_images(self, scene_dir):
        cameras_dir = os.path.join(scene_dir, "cameras")
        cameras = []

        for camera_name in self.camera_names:
            image_path = os.path.join(cameras_dir, f"{camera_name}.jpg")
            image = Image.open(image_path).convert("RGB")

            if self.transform is not None:
                image = self.transform(image)
            else:
                image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

            cameras.append(image)
        
        cameras = torch.stack(cameras, dim=0)   # (num_cameras, C, H, W)

        return cameras

    def load_trajectory(self, path, num_points):
        trajectory = np.load(path)

        if trajectory.ndim != 2 or trajectory.shape[1] != 2:
            raise ValueError(
                f"Expected trajectory with shape (N, 2), "
                f"got {trajectory.shape} from {path}"
            )

        trajectory = trajectory.astype(np.float32)
        trajectory = trajectory[:num_points]
        trajectory = np.vstack([np.zeros((1, 2), dtype=np.float32), trajectory])

        trajectory = np.diff(trajectory, axis=0)

        # Short trajectories are padded by repeating the last displacement
        # (constant-velocity extrapolation), so every sample returns exactly
        # ``num_points`` targets, as the model expects.
        if trajectory.shape[0] < num_points:
            if trajectory.shape[0]:
                last = trajectory[-1:]
            else:
                last = np.zeros((1, 2), np.float32)
            pad_rows = num_points - trajectory.shape[0]
            trajectory = np.concatenate(
                [trajectory, np.repeat(last, pad_rows, axis=0)], axis=0
            )

        trajectory = trajectory / self.scale
        trajectory = torch.from_numpy(trajectory)

        return trajectory

    def __getitem__(self, idx):

        scene_dir = self.samples[idx]
        images = self.load_images(scene_dir)

        past_path = os.path.join(scene_dir, "past_trajectory.npy")
        past_trajectory = self.load_trajectory(past_path, self.past_traj_points)

        future_path = os.path.join(scene_dir, "future_trajectory.npy")
        future_trajectory = self.load_trajectory(future_path, self.future_traj_points)

        # ``metadata.json`` is optional. Keep the field a string so that the
        # default collate function can batch samples with and without it.
        intent = "UNKNOWN"
        metadata_path = os.path.join(scene_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path) as f:
                intent = json.load(f).get("intent", "UNKNOWN")

        return {
            "images": images,
            "past_trajectory": past_trajectory,
            "future_trajectory": future_trajectory,
            "intent": intent,
        }



if __name__ == "__main__":
    import matplotlib.pyplot as plt

    root_dir = "../../../../mnt/nfs-share/AI_Datasets/_unzipped/waymoE2E"
    scale = 1.0

    dataset = DatasetE2E(
        root_dir=root_dir,
        split="val",
        future_traj_points=20,
        past_traj_points=20,
        scale=scale,
    )

    print(f"Dataset size: {len(dataset)}")

    sample_idx = 1546
    sample = dataset[sample_idx]

    images = sample["images"]
    past_trajectory = sample["past_trajectory"]
    future_trajectory = sample["future_trajectory"]
    intent = sample["intent"]

    print("Images shape:", images.shape)
    print("Past trajectory shape:", past_trajectory.shape)
    print("Future trajectory shape:", future_trajectory.shape)
    print(intent)

    camera_names = [
        "Front",
        "Front Left",
        "Front Right",
        "Side Left",
        "Side Right",
        "Rear Left",
        "Rear",
        "Rear Right",
    ]

    images_np = images.numpy()
    past = past_trajectory.numpy()
    future = future_trajectory.numpy()

    fig = plt.figure(figsize=(16, 10))

    for i in range(8):

        ax = plt.subplot(3, 4, i + 1)
        image = images_np[i].transpose(1, 2, 0)

        ax.imshow(image)
        ax.set_title(camera_names[i])
        ax.axis("off")

    ax = plt.subplot(3, 4, (9, 12))

    past = np.cumsum(past, axis=0) * scale
    future = np.cumsum(future, axis=0) * scale

    ax.plot(past[:, 0], past[:, 1], "-o", markersize=3, label="Past trajectory")
    ax.plot(future[:, 0], future[:, 1], "-o", markersize=3, label="Future trajectory")

    # Current vehicle position
    ax.scatter(0, 0, s=120, marker="*", label="Current vehicle", zorder=5)

    ax.set_xlabel("X / Forward [m]")
    ax.set_ylabel("Y / Left [m]")
    ax.set_title("Past and Future Trajectory")

    ax.axis("equal")
    ax.grid(True)
    ax.legend()

    output_dir = "test"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"dataset_sample_{sample_idx}.png")

    plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Figure saved to: {output_path}")
    plt.show()

    # Original cameras
    fig = plt.figure(figsize=(16, 8))

    scene_dir = dataset.samples[sample_idx]
    cameras_dir = os.path.join(scene_dir, "cameras")

    for i, camera_name in enumerate(dataset.camera_names):
        ax = plt.subplot(2, 4, i + 1)
        img = Image.open(os.path.join(cameras_dir, f"{camera_name}.jpg")).convert("RGB")
        ax.imshow(img)
        ax.set_title(camera_names[i])
        ax.axis("off")

    plt.tight_layout()
    original_output = os.path.join(output_dir, f"dataset_sample_{sample_idx}_original.png")
    plt.savefig(original_output, dpi=300, bbox_inches="tight")
    print(f"Original cameras saved to: {original_output}")
    plt.show()


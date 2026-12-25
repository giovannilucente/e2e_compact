import os
import glob
import json
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image


class DatasetE2E(Dataset):
    def __init__(self, root_dir, transform=None, num_future_samples=100, history=5, scale=10.0):
        self.root_dir = root_dir
        self.transform = transform
        self.num_future_samples = num_future_samples
        self.history = history
        self.EARTH_RADIUS = 6378137.0
        self.SCALE = scale

        self.bad_episodes = {
            "episode_1101",
            "episode_1250",
            "episode_1285",
            "episode_1414",
            "episode_1431",
            "episode_1580",
            "episode_1936",
            "episode_2006",
            "episode_2130",
            "episode_2142"
        }

        self.camera_names = [
            "front_left",
            "left_forward",
            "right_forward",
            "left_backward",
            "right_backward",
            "rear",
        ]

        # Collect samples
        all_image_paths = sorted(glob.glob(f"{self.root_dir}/episode_*/sample_*/front_left.png"))
        self.samples = []

        for img_path in tqdm(all_image_paths, desc="Collecting samples"):
            sample_dir = os.path.dirname(img_path)

            episode_name = os.path.basename(os.path.dirname(sample_dir))

            if episode_name in self.bad_episodes:
                continue
                
            vehicle_path = os.path.join(sample_dir, "observation_state_vehicle.json")

            if not os.path.exists(vehicle_path):
                continue

            try:
                with open(vehicle_path) as f:
                    json.load(f)
            except json.JSONDecodeError:
                continue

            episode_dir = os.path.dirname(sample_dir)
            sample_idx = int(os.path.basename(sample_dir).split("_")[1])
            valid = True
            
            if sample_idx < self.history - 1:
                continue

            for i in range(1, self.num_future_samples + 1):
                future_vehicle = os.path.join(episode_dir, f"sample_{sample_idx+i:04d}", "observation_state_vehicle.json")
                if not os.path.exists(future_vehicle):
                    valid = False
                    break

            if not valid:
                continue

            self.samples.append(img_path)

        if len(self.samples) == 0:
            raise ValueError(f"No valid samples found in {root_dir}")


    def __len__(self):
        return len(self.samples)


    def gps_to_local_xy(self, lat_deg, lon_deg, lat0, lon0):
        lat = np.deg2rad(lat_deg)
        lon = np.deg2rad(lon_deg)
        x = ((lon - lon0) * np.cos(lat0) * self.EARTH_RADIUS)
        y = ((lat - lat0) * self.EARTH_RADIUS)

        return x, y


    def world_to_vehicle(self, x, y, theta):
        x_vehicle = (np.sin(theta) * x + np.cos(theta) * y)
        y_vehicle = ( - np.cos(theta) * x + np.sin(theta) * y)

        return x_vehicle, y_vehicle


    def compute_future_trajectory(self, sample_dir):
        # Current vehicle state
        with open(os.path.join(sample_dir, "observation_state_vehicle.json")) as f:
            vehicle = json.load(f)

        lat0 = np.deg2rad(vehicle["hp_loc_latitude"])
        lon0 = np.deg2rad(vehicle["hp_loc_longitude"])

        heading_deg = vehicle["heading"]
        theta = np.deg2rad(heading_deg)

        # Find current sample index
        episode_dir = os.path.dirname(sample_dir)
        sample_name = os.path.basename(sample_dir)

        current_idx = int(sample_name.split("_")[1])
        trajectory = []

        prev_x = 0.0
        prev_y = 0.0

        # Load future positions
        for i in range(1, self.num_future_samples + 1):
            future_sample = os.path.join(episode_dir, f"sample_{current_idx+i:04d}", "observation_state_vehicle.json")

            if not os.path.exists(future_sample):
                break

            with open(future_sample) as f:
                future_vehicle = json.load(f)

            x, y = self.gps_to_local_xy(future_vehicle["hp_loc_latitude"], future_vehicle["hp_loc_longitude"], lat0, lon0)
            xv, yv = self.world_to_vehicle(x, y, theta)

            # Compute displacement
            dx = xv - prev_x
            dy = yv - prev_y

            trajectory.append([dx / self.SCALE, dy / self.SCALE])

            # Update previous position
            prev_x = xv
            prev_y = yv

        return torch.tensor(trajectory, dtype=torch.float32)
    

    def interpolate_waypoints(self, points, num_points):
        points = np.asarray(points)

        if len(points) == 0:
            return np.zeros((num_points, 2))

        if len(points) == 1:
            return np.repeat(points, num_points, axis=0)

        seg_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        dist = np.concatenate([[0], np.cumsum(seg_lengths)])
        target_dist = np.linspace(0, dist[-1], num_points)

        x = np.interp(target_dist, dist, points[:, 0])
        y = np.interp(target_dist, dist, points[:, 1])

        return np.stack([x, y], axis=1)


    def load_waypoints(self, sample_dir):
        # Current vehicle state
        with open(os.path.join(sample_dir, "observation_state_vehicle.json")) as f:
            vehicle = json.load(f)

        lat0 = np.deg2rad(vehicle["hp_loc_latitude"])
        lon0 = np.deg2rad(vehicle["hp_loc_longitude"])

        heading_deg = vehicle["heading"]
        theta = np.deg2rad(heading_deg)

        coords = []

        with open(os.path.join(sample_dir, "observation_state_waypoints.json")) as f:
            data = json.load(f)

            for (long, lat) in data["waypoints"]:
                x, y = self.gps_to_local_xy(lat, long, lat0, lon0)
                xv, yv = self.world_to_vehicle(x, y, theta)
                coords.append([xv, yv])

        coords = self.interpolate_waypoints(coords, self.num_future_samples)
        waypoints = []
        prev = np.array([0.0, 0.0])

        for p in coords:
            delta = (p - prev) / self.SCALE
            waypoints.append(delta.tolist())
            prev = p

        return torch.tensor(waypoints, dtype=torch.float32)


    def load_images(self, sample_dir):
        episode_dir = os.path.dirname(sample_dir)
        current_idx = int(os.path.basename(sample_dir).split("_")[1])

        frames = []

        for dt in range(self.history):
            sample_idx = current_idx - (self.history - 1 - dt)

            sample = os.path.join(
                episode_dir,
                f"sample_{sample_idx:04d}"
            )

            cameras = []

            for cam in self.camera_names:
                img = Image.open(os.path.join(sample, f"{cam}.png")).convert("RGB")

                if self.transform:
                    img = self.transform(img)

                cameras.append(img)

            cameras = torch.stack(cameras)      # (6,3,H,W)
            frames.append(cameras)

        frames = torch.stack(frames)            # (T,6,3,H,W)

        return frames


    def __getitem__(self, idx):
        image_path = self.samples[idx]
        sample_dir = os.path.dirname(image_path)

        return {
            "images": self.load_images(sample_dir),
            "waypoints": self.load_waypoints(sample_dir),
            "trajectory": self.compute_future_trajectory(sample_dir),
        }


def compute_dataset_statistics(dataset):
    traj_values = []
    traj_abs_values = []
    waypoint_values = []

    for idx in tqdm(range(len(dataset)), desc="Computing statistics"):
        _, trajectory, waypoints = dataset[idx]

        # trajectory: (T,2) normalized deltas
        traj_values.append(trajectory.numpy())

        # reconstruct absolute trajectory in meters
        traj_abs = torch.cumsum(trajectory * dataset.SCALE, dim=0)
        traj_abs_values.append(traj_abs.numpy())

        # waypoints in meters
        waypoint_values.append(waypoints.numpy())

    traj_values = np.concatenate(traj_values, axis=0)
    traj_abs_values = np.concatenate(traj_abs_values, axis=0)
    waypoint_values = np.concatenate(waypoint_values, axis=0)

    print("\n========== DATASET STATISTICS ==========")
    print(f"Number of samples: {len(dataset)}")

    print("\n--- Delta trajectory (normalized) ---")
    print("dx:")
    print(f"  min:  {traj_values[:,0].min():.4f}")
    print(f"  max:  {traj_values[:,0].max():.4f}")
    print(f"  mean: {traj_values[:,0].mean():.4f}")
    print(f"  std:  {traj_values[:,0].std():.4f}")

    print("dy:")
    print(f"  min:  {traj_values[:,1].min():.4f}")
    print(f"  max:  {traj_values[:,1].max():.4f}")
    print(f"  mean: {traj_values[:,1].mean():.4f}")
    print(f"  std:  {traj_values[:,1].std():.4f}")

    print("\n--- Delta trajectory (meters) ---")
    traj_m = traj_values * dataset.SCALE

    print("dx:")
    print(f"  min:  {traj_m[:,0].min():.3f} m")
    print(f"  max:  {traj_m[:,0].max():.3f} m")
    print(f"  mean: {traj_m[:,0].mean():.3f} m")
    print(f"  std:  {traj_m[:,0].std():.3f} m")

    print("dy:")
    print(f"  min:  {traj_m[:,1].min():.3f} m")
    print(f"  max:  {traj_m[:,1].max():.3f} m")
    print(f"  mean: {traj_m[:,1].mean():.3f} m")
    print(f"  std:  {traj_m[:,1].std():.3f} m")

    print("\n--- Absolute future trajectory (meters) ---")
    print("x forward:")
    print(f"  min:  {traj_abs_values[:,0].min():.3f} m")
    print(f"  max:  {traj_abs_values[:,0].max():.3f} m")

    print("y lateral:")
    print(f"  min:  {traj_abs_values[:,1].min():.3f} m")
    print(f"  max:  {traj_abs_values[:,1].max():.3f} m")

    print("\n--- Waypoints (meters) ---")
    print("x forward:")
    print(f"  min:  {waypoint_values[:,0].min():.3f} m")
    print(f"  max:  {waypoint_values[:,0].max():.3f} m")

    print("y lateral:")
    print(f"  min:  {waypoint_values[:,1].min():.3f} m")
    print(f"  max:  {waypoint_values[:,1].max():.3f} m")

    print("========================================\n")


if __name__ == "__main__":
    from torchvision import transforms
    from torchvision.transforms.functional import pad
    import matplotlib.pyplot as plt

    root_dir = "../../../../mnt/nfs-share/AI_Datasets/_unzipped/L2D/validation_dataset"
    
    def pad_center_256(img):
        w, h = img.size
        pad_w = 256 - w
        pad_h = 256 - h

        left   = pad_w // 2
        right  = pad_w - left
        top    = pad_h // 2
        bottom = pad_h - top

        return pad(img, padding=[left, top, right, bottom], fill=0)

    transform = transforms.Compose([
        transforms.Resize(256),      # shortest side = 256
        pad_center_256,   # center the image
        transforms.ToTensor()
    ])
    dataset = DatasetE2E(
        root_dir=root_dir,
        transform=transform,
        num_future_samples=30,
        scale=10
    )

    #compute_dataset_statistics(dataset)

    print(f"Dataset size: {len(dataset)}")

    sample = dataset[1546]

    images = sample["images"]
    trajectory = sample["trajectory"]
    waypoints = sample["waypoints"]

    print("Images shape:", images.shape)        # (T, CAM, C, H, W)
    print("Trajectory shape:", trajectory.shape)
    print("Waypoints shape:", waypoints.shape)

    current_images = images[-1]

    camera_names = [
        "Front Left",
        "Left Forward",
        "Right Forward",
        "Left Backward",
        "Right Backward",
        "Rear",
    ]

    fig = plt.figure(figsize=(16, 8))

    # Cameras
    for i in range(6):
        ax = plt.subplot(2, 4, i + 1)
        ax.imshow(current_images[i].permute(1, 2, 0))
        ax.set_title(camera_names[i])
        ax.axis("off")

    # Trajectory
    ax = plt.subplot(2, 4, (7, 8))

    traj = trajectory.numpy()
    traj = np.cumsum(traj, axis=0) * dataset.SCALE

    wayp = waypoints.numpy()
    wayp = np.cumsum(wayp, axis=0) * dataset.SCALE

    ax.plot(traj[:, 0], traj[:, 1], "-o", markersize=3, label="Future trajectory")
    ax.plot(wayp[:, 0], wayp[:, 1], "-o", markersize=3, label="Waypoints")
    ax.scatter(0, 0, c="red", s=120, marker="*", label="Current vehicle")

    ax.set_xlabel("Forward [m]")
    ax.set_ylabel("Left [m]")
    ax.set_title("Trajectory / Waypoints")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    os.makedirs("test_end2end", exist_ok=True)

    output_path = os.path.join("test_end2end", "dataset_sample_test.png")

    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Figure saved to: {output_path}")

    plt.show()
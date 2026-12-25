"""Read an indexed DROID window of three latent views and measured actions."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DroidWindows(Dataset):
    def __init__(self, args, mode, samples=None):
        self.args, self.mode = args, mode
        self.root = Path(args.dataset_root_path) / "droid"
        meta = Path(args.dataset_meta_info_path) / "droid"
        self.samples = samples if samples is not None else json.loads((meta / f"{mode}_sample.json").read_text())
        stats = json.loads((meta / "stat.json").read_text())
        self.bounds = np.asarray(stats["state_01"]), np.asarray(stats["state_99"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        annotation = self.root / self.args.annotation_name / self.mode / f"{sample['episode_id']}.json"
        label = json.loads(annotation.read_text())
        poses = np.asarray(label["observation.state.cartesian_position"])
        stride = int(label.get("state_down_sample", self.args.down_sample))
        skip = 1 if self.mode == "val" else random.randint(1, 2)
        frames = sample["frame_ids"][0] + skip * np.arange(-self.args.num_history, self.args.num_frames)
        frames = np.clip(frames, 0, (len(poses) - 1) // stride)
        state_ids = frames * stride
        gripper = np.asarray(label["observation.state.gripper_position"]).reshape(-1, 1)
        action = np.concatenate((poses[state_ids], gripper[state_ids]), axis=1)
        low, high = self.bounds
        action = np.clip(2 * (action - low) / (high - low + 1e-8) - 1, -1, 1)

        views = []
        latent_ids = frames + int(label.get("latent_frame_offset", 0))
        for camera in range(3):
            relative = label["latent_videos"][camera]["latent_video_path"]
            path = self.root / relative
            if not path.is_file():
                path = self.root / relative.replace("latent_videos", "latent_videos_svd")
            latent = torch.load(path, map_location="cpu", weights_only=True)
            views.append(latent[np.minimum(latent_ids, len(latent) - 1)])
        return {"latent": torch.cat(views, dim=2).float(), "action": torch.from_numpy(action).float(),
                "text": label["texts"][0] if label.get("texts") else ""}

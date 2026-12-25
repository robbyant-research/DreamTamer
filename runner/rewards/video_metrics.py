from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


FrameMetric = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LPIPSGeometryOutput:
    reward: float
    balanced_distance: float
    mean_view_distance: float
    worst_view_distance: float
    per_view_distance: dict[str, float]
    balanced_psnr_db: float
    per_view_psnr_db: dict[str, float]
    frames_per_view: dict[str, int]
    balanced_ssim: float | None = None
    per_view_ssim: dict[str, float] | None = None

    def to_geometry_dict(self) -> dict:
        result = {
            "enabled": True,
            "metric": "lpips",
            "reward": self.reward,
            "metrics": {
                "lpips_reward": 1.0 - self.balanced_distance,
                "balanced_lpips_distance": self.balanced_distance,
                "mean_view_lpips_distance": self.mean_view_distance,
                "worst_view_lpips_distance": self.worst_view_distance,
                "per_view_lpips_distance": self.per_view_distance,
                # PSNR is diagnostic in LPIPS mode and part of the optional
                # multiview visual objective.
                "balanced_psnr_db": self.balanced_psnr_db,
                "per_view_psnr_db": self.per_view_psnr_db,
                "frames_per_view": self.frames_per_view,
            },
        }
        if self.balanced_ssim is not None:
            result["metric"] = "multiview"
            result["metrics"].update(
                multiview_reward=self.reward,
                balanced_ssim=self.balanced_ssim,
                per_view_ssim=self.per_view_ssim,
            )
        return result


class LPIPSMetric:
    """Small stateful wrapper around the official ``lpips`` package."""

    def __init__(
        self,
        *,
        net: str = "alex",
        version: str = "0.1",
        device: str | torch.device = "cuda",
        model_path: str | None = None,
        trunk_checkpoint: str | None = None,
        precision: str = "fp32",
    ) -> None:
        if precision not in {"fp32", "bf16"}:
            raise ValueError(f"LPIPS precision must be fp32 or bf16, got {precision!r}")
        self.precision = precision
        if trunk_checkpoint:
            checkpoint = Path(trunk_checkpoint).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"LPIPS trunk checkpoint is missing: {checkpoint}")
            # torchvision expects <TORCH_HOME>/hub/checkpoints/<filename>.
            if checkpoint.parent.name != "checkpoints" or checkpoint.parent.parent.name != "hub":
                raise ValueError(
                    "lpips_trunk_checkpoint must live under "
                    "<TORCH_HOME>/hub/checkpoints"
                )
            os.environ["TORCH_HOME"] = str(checkpoint.parent.parent.parent)
        try:
            import lpips
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "LPIPS reward requires lpips==0.1.4; install "
                "the shared dependencies (pip install -r requirements.txt)"
            ) from exc

        requested_device = torch.device(device)
        if requested_device.type == "cuda" and requested_device.index is None:
            requested_device = torch.device("cuda", torch.cuda.current_device())
        kwargs = {
            "net": str(net),
            "version": str(version),
            "spatial": False,
            "verbose": False,
        }
        if model_path:
            kwargs["model_path"] = str(Path(model_path).expanduser().resolve())
        devices = (
            [requested_device.index]
            if requested_device.type == "cuda" and requested_device.index is not None
            else []
        )
        # Model construction should not perturb the explicitly checkpointed
        # rollout RNG stream.
        with torch.random.fork_rng(devices=devices):
            self.model = lpips.LPIPS(**kwargs).eval().to(requested_device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = requested_device

    @torch.no_grad()
    def __call__(self, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda":
            # Pin autocast explicitly: Genie uses historical BF16; other
            # callers retain FP32. Never inherit SAM3's ambient precision.
            prior_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                with torch.autocast(
                    "cuda", enabled=self.precision == "bf16",
                    dtype=torch.bfloat16, cache_enabled=False,
                ), torch.backends.cudnn.flags(
                    benchmark=False, deterministic=True, allow_tf32=False
                ):
                    values = self.model(
                        gt.to(self.device), pred.to(self.device), normalize=False
                    )
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prior_matmul_tf32
        else:
            values = self.model(gt.to(self.device), pred.to(self.device), normalize=False)
        return values.reshape(values.shape[0], -1).mean(dim=1).float().cpu()


def _resize_gt_like_pred(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if gt.shape == pred.shape:
        return gt
    if gt.ndim != 3 or pred.ndim != 3 or gt.shape[2] != 3 or pred.shape[2] != 3:
        raise ValueError(f"LPIPS frames must be HxWx3 RGB arrays, got {gt.shape} and {pred.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(gt)).permute(2, 0, 1)[None].float()
    resized = F.interpolate(
        tensor,
        size=pred.shape[:2],
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return resized[0].permute(1, 2, 0).numpy() if np.issubdtype(gt.dtype, np.floating) else resized[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def _frames01(frames: Sequence[np.ndarray]) -> torch.Tensor:
    source = np.stack(frames)
    pixels = torch.from_numpy(source).permute(0, 3, 1, 2).float()
    if np.issubdtype(source.dtype, np.floating):
        if not np.isfinite(source).all() or source.min() < 0 or source.max() > 1:
            raise ValueError("Floating video inputs must be RGB in [0,1]")
        return pixels
    if source.dtype != np.uint8:
        raise ValueError("Expected float [0,1] or uint8 RGB")
    return pixels / 255.


def _frame_tensor(frames):
    return _frames01(frames) * 2. - 1.


def _mean_psnr(gt: Sequence[np.ndarray], pred: Sequence[np.ndarray]) -> float:
    values = []
    for gt_frame, pred_frame in zip(gt, pred):
        error = np.mean(
            (gt_frame.astype(np.float64) - pred_frame.astype(np.float64)) ** 2
        )
        values.append(100.0 if error == 0 else 10.0 * math.log10((255.0**2) / error))
    return float(np.mean(values))


def compute_lpips_geometry_from_frames(
    gt_frames: Mapping[str, Sequence[np.ndarray]],
    pred_frames: Mapping[str, Sequence[np.ndarray]],
    *,
    metric: FrameMetric,
    cameras: Sequence[str] = ("head", "hand_left", "hand_right"),
    future_start: int = 4,
    future_end: int = 28,
    mean_weight: float = 0.6,
    worst_weight: float = 0.4,
    batch_size: int = 4,
    reward_mode: str = "lpips",
) -> LPIPSGeometryOutput:
    if reward_mode not in {"lpips", "multiview"}:
        raise ValueError(f"unknown perceptual reward mode: {reward_mode}")
    if future_start < 0 or future_end < future_start:
        raise ValueError("invalid LPIPS future-frame interval")
    if batch_size < 1:
        raise ValueError("LPIPS batch_size must be positive")
    if mean_weight < 0 or worst_weight < 0 or mean_weight + worst_weight <= 0:
        raise ValueError("LPIPS view weights must be non-negative and not both zero")

    per_view_distance: dict[str, float] = {}
    per_view_psnr: dict[str, float] = {}
    frames_per_view: dict[str, int] = {}
    per_view_ssim: dict[str, float] = {}
    for camera in cameras:
        if camera not in gt_frames or camera not in pred_frames:
            raise KeyError(f"missing LPIPS camera pair: {camera}")
        stop = min(len(gt_frames[camera]), len(pred_frames[camera]), future_end + 1)
        if stop <= future_start:
            raise ValueError(
                f"{camera} has no frames in [{future_start}, {future_end}]"
            )
        gt = []
        pred = []
        for index in range(future_start, stop):
            pred_frame = np.asarray(pred_frames[camera][index])
            gt_frame = _resize_gt_like_pred(
                np.asarray(gt_frames[camera][index]), pred_frame
            )
            gt.append(gt_frame)
            pred.append(pred_frame)
        distances = []
        ssim_values = []
        psnr_values = []
        for offset in range(0, len(gt), batch_size):
            values = metric(
                _frame_tensor(gt[offset : offset + batch_size]),
                _frame_tensor(pred[offset : offset + batch_size]),
            )
            values = torch.as_tensor(values, dtype=torch.float32).flatten()
            expected = min(batch_size, len(gt) - offset)
            if values.numel() != expected or not torch.isfinite(values).all():
                raise ValueError(
                    f"LPIPS metric returned {values.numel()} invalid values for batch {expected}"
                )
            distances.extend(float(value) for value in values)
            if reward_mode == "multiview":
                from torchmetrics.functional.image import structural_similarity_index_measure

                # Same SSIM and finite PSNR definitions as the training objective.
                # Keep these reductions FP32, independent of LPIPS autocast.
                device = getattr(metric, "device", "cpu")
                gt01 = _frames01(gt[offset : offset + batch_size])
                pred01 = _frames01(pred[offset : offset + batch_size])
                gt01, pred01 = gt01.to(device), pred01.to(device)
                with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
                    ssim = structural_similarity_index_measure(
                        pred01, gt01, data_range=1.0, reduction="none"
                    )
                    mse = (pred01 - gt01).square().mean(dim=(1, 2, 3))
                    psnr = 10 * torch.log10(1 / mse.clamp_min(1e-8))
                if not torch.isfinite(ssim).all() or not torch.isfinite(psnr).all():
                    raise ValueError("non-finite multiview visual metrics")
                ssim_values.extend(ssim.flatten().tolist())
                psnr_values.extend(psnr.flatten().tolist())
        per_view_distance[camera] = float(np.mean(distances))
        per_view_psnr[camera] = (
            float(np.mean(psnr_values)) if reward_mode == "multiview"
            else _mean_psnr(gt, pred)
        )
        if reward_mode == "multiview":
            per_view_ssim[camera] = float(np.mean(ssim_values))
        frames_per_view[camera] = len(gt)

    distance_values = list(per_view_distance.values())
    mean_distance = float(np.mean(distance_values))
    worst_distance = float(np.max(distance_values))
    weight_sum = mean_weight + worst_weight
    balanced_distance = float(
        (mean_weight * mean_distance + worst_weight * worst_distance) / weight_sum
    )
    psnr_values = list(per_view_psnr.values())
    balanced_psnr = float(
        (mean_weight * np.mean(psnr_values) + worst_weight * np.min(psnr_values))
        / weight_sum
    )
    balanced_ssim = None
    reward = 1.0 - balanced_distance
    if reward_mode == "multiview":
        ssim_values = list(per_view_ssim.values())
        balanced_ssim = float(
            (mean_weight * np.mean(ssim_values) + worst_weight * np.min(ssim_values))
            / weight_sum
        )
        reward = balanced_ssim + balanced_psnr / 32.0 - balanced_distance
    return LPIPSGeometryOutput(
        reward=reward,
        balanced_distance=balanced_distance,
        mean_view_distance=mean_distance,
        worst_view_distance=worst_distance,
        per_view_distance=per_view_distance,
        balanced_psnr_db=balanced_psnr,
        per_view_psnr_db=per_view_psnr,
        frames_per_view=frames_per_view,
        balanced_ssim=balanced_ssim,
        per_view_ssim=per_view_ssim or None,
    )


def read_rgb_video(path: str | Path, *, max_frames: int) -> list[np.ndarray]:
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("LPIPS video reward requires opencv-python") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open LPIPS video: {path}")
    frames = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"LPIPS video has no decodable frames: {path}")
    return frames


def compute_lpips_geometry_from_videos(
    all_camera_videos: Mapping[str, Mapping[str, str]],
    *,
    metric: FrameMetric,
    cameras: Sequence[str] = ("head", "hand_left", "hand_right"),
    max_frames: int = 29,
    future_start: int = 4,
    future_end: int = 28,
    mean_weight: float = 0.6,
    worst_weight: float = 0.4,
    batch_size: int = 4,
    reward_mode: str = "lpips",
) -> LPIPSGeometryOutput:
    gt = {
        camera: read_rgb_video(all_camera_videos[camera]["gt"], max_frames=max_frames)
        for camera in cameras
    }
    pred = {
        camera: read_rgb_video(all_camera_videos[camera]["pred"], max_frames=max_frames)
        for camera in cameras
    }
    return compute_lpips_geometry_from_frames(
        gt,
        pred,
        metric=metric,
        cameras=cameras,
        future_start=future_start,
        future_end=future_end,
        mean_weight=mean_weight,
        worst_weight=worst_weight,
        batch_size=batch_size,
        reward_mode=reward_mode,
    )

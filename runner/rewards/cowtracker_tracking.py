"""Local-checkpoint dense CoWTracker inference for foreground motion scoring."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from runner.native import VENDOR
COWTRACKER_SRC = str(VENDOR/"cowtracker")
COWTRACKER_CKPT = ""

MAX_FRAMES = 256            # Maximum frames per CoWTracker forward pass.
VISIBILITY_THRESHOLD = 0.5  # Visibility threshold on confidence scores.
PATCH_ALIGN = 112           # VGGT DINOv2 patch alignment for input height/width.
_cowtracker = None


@dataclass
class DenseTracks:
    """Dense per-pixel point tracks across a video clip.

    tracks:     ``(T, H, W, 2)`` float32 absolute ``(x, y)`` pixel coordinates.
    visibility: ``(T, H, W)`` bool mask (``vis >= VISIBILITY_THRESHOLD``).
    confidence: ``(T, H, W)`` float32 raw tracking confidence.
    """

    tracks: np.ndarray
    visibility: np.ndarray
    confidence: np.ndarray


def get_cowtracker():
    """Lazy-load a CoWTracker singleton from the configured local checkpoint."""
    global _cowtracker
    if _cowtracker is not None:
        return _cowtracker
    if not os.path.isdir(COWTRACKER_SRC):
        raise FileNotFoundError(
            f"Missing CoWTracker source at {COWTRACKER_SRC}. Restore third_party/cowtracker from this repository."
        )
    if not os.path.isfile(COWTRACKER_CKPT):
        raise FileNotFoundError(
            f"CoWTracker checkpoint not found at {COWTRACKER_CKPT!r}. Set COWTRACKER_CHECKPOINT to the local weight file (see docs/setup.md)."
        )

    sys.path.insert(0, COWTRACKER_SRC)
    from cowtracker import CoWTracker   # noqa: PLC0415  (lazy import for GPU environments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    _cowtracker = CoWTracker.from_checkpoint(
        checkpoint_path=COWTRACKER_CKPT, device=device, dtype=dtype
    )
    return _cowtracker


def cowtracker_ready() -> bool:
    """Lightweight readiness check without loading model weights."""
    return os.path.isdir(COWTRACKER_SRC) and os.path.isfile(COWTRACKER_CKPT)


def track_dense(
    video_frames,
    max_frames: Optional[int] = None,
) -> DenseTracks:
    """Run dense CoWTracker point tracking over a video clip.

    Args:
        video_frames: ``(T, H, W, 3)`` uint8 BGR frames.
        max_frames: Optional prefix length limit (capped at ``MAX_FRAMES``).

    Returns:
        ``DenseTracks`` with dense tracks, visibility, and confidence.
    """
    frames = np.asarray(video_frames)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected video_frames with shape (T, H, W, 3), got {frames.shape}")
    if not np.issubdtype(frames.dtype, np.integer) and frames.max() <= 1.0:
        raise ValueError("Expected uint8 video_frames in [0, 255], got normalized floats")
    if max_frames is not None:
        frames = frames[:max_frames]
    T, H, W = frames.shape[:3]
    if T > MAX_FRAMES:
        raise ValueError(f"CoWTracker supports at most {MAX_FRAMES} frames per pass, got {T}")
    pad_h = (PATCH_ALIGN - H % PATCH_ALIGN) % PATCH_ALIGN
    pad_w = (PATCH_ALIGN - W % PATCH_ALIGN) % PATCH_ALIGN
    model = get_cowtracker()
    device = next(model.parameters()).device

    rgb = np.ascontiguousarray(frames[..., ::-1])          # BGR -> RGB
    tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().to(device)
    if pad_h or pad_w:
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h))

    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                pred = model.forward(video=tensor, queries=None)
        else:
            pred = model.forward(video=tensor, queries=None)

    track = pred["track"][0].detach().cpu().numpy()   # (T,H+pad_h,W+pad_w,2)
    vis = pred["vis"][0].detach().cpu().numpy()       # (T,H+pad_h,W+pad_w)
    conf = pred["conf"][0].detach().cpu().numpy()     # (T,H+pad_h,W+pad_w)
    if pad_h or pad_w:
        track = track[:, :H, :W]
        vis = vis[:, :H, :W]
        conf = conf[:, :H, :W]
    return DenseTracks(
        tracks=track,
        visibility=vis >= VISIBILITY_THRESHOLD,
        confidence=conf,
    )

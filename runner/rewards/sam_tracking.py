"""Text-prompted SAM3 video segmentation for foreground robot-arm masks.

Runs independent text-prompted segmentation on GT or predicted frames using
``build_sam3_video_model`` from ``third_party/sam3`` (no first-frame mask):
``init_state(video) -> add_prompt(text_str=prompt) -> propagate_in_video``.
Setting ``confidence=0`` disables detection/new-object score filtering.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from threading import Lock

import numpy as np
import torch
from PIL import Image

from runner.native import VENDOR
SAM3_SRC = str(VENDOR/"sam3")
SAM3_CKPT = ""

_sam3_video = None
_sam3_lock = Lock()


@contextmanager
def _rank_local_sam3_environment():
    """Hide the trainer process group while constructing rank-local SAM3.

    SAM3 snapshots ``RANK``/``WORLD_SIZE`` in several constructors (and one
    import-time constant).  Changing model attributes only after construction
    is therefore too late for all internal sizing decisions.  Reward inference
    is deliberately local to each trainer rank, so construct it as rank 0 of a
    private world of size 1, then restore torchrun's environment unchanged.
    """
    overrides = {"RANK": "0", "WORLD_SIZE": "1"}
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _force_rank_local_inference(model):
    """Keep reward-side SAM3 independent from the trainer process group.

    ``torchrun`` exports RANK/WORLD_SIZE for distributed training.  SAM3 reads those
    variables in its constructors and otherwise assumes that all trainer ranks
    jointly execute one SAM3 inference, issuing collectives from reward worker
    threads.  In this project every rank evaluates its own local rollouts, so
    SAM3 must remain a single-process model on that rank's current CUDA device.
    """
    detector = getattr(model, "detector", None)
    if detector is None or not hasattr(model, "rank") or not hasattr(model, "world_size"):
        raise TypeError("unexpected SAM3 video model: missing distributed inference attributes")
    if not hasattr(detector, "rank") or not hasattr(detector, "world_size"):
        raise TypeError("unexpected SAM3 detector: missing distributed inference attributes")
    model.rank = 0
    model.world_size = 1
    detector.rank = 0
    detector.world_size = 1
    if hasattr(model, "_dist_pg_cpu"):
        model._dist_pg_cpu = None
    return model


def get_sam3_video_model():
    """Lazy-load a rank-local SAM3 video model singleton from the local checkpoint."""
    global _sam3_video
    if _sam3_video is not None:
        return _sam3_video
    with _sam3_lock:
        if _sam3_video is not None:
            return _sam3_video
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with _rank_local_sam3_environment():
            sys.path.insert(0, SAM3_SRC)
            from sam3.model_builder import build_sam3_video_model

            _sam3_video = build_sam3_video_model(
                device=device, checkpoint_path=SAM3_CKPT, load_from_HF=False
            )
        _force_rank_local_inference(_sam3_video)
        _sam3_video.eval()
    return _sam3_video


def _sam3_inference_autocast():
    """Use the mixed-precision context required by a full SAM3 video pass.

    SAM3's detector can return BF16 tracker-backbone features (in particular
    after its propagation path has been compiled), while the tracker mask
    decoder keeps FP32 convolution parameters.  Keep initialization, prompting,
    and generator iteration in one CUDA BF16 autocast scope so every detector
    re-entry casts those convolution parameters consistently.  This project
    calls the underlying video model directly, so it must provide that scope.
    """
    return torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_available(),
    )


DEFAULT_EEF_PROMPT = "robot arm"


def track_masks(
    video_frames,
    prompt: str = DEFAULT_EEF_PROMPT,
    confidence: float = 0.5,
    max_frames: int | None = None,
) -> np.ndarray:
    """Segment foreground masks across a video using a text prompt only.

    Args:
        video_frames: ``(T, H, W, 3)`` uint8 BGR array, or a video file path.
        prompt: Text prompt such as ``"robot arm"`` or ``"left gripper"``.
        confidence: Detection threshold; ``0`` disables confidence filtering.

    Returns:
        Boolean mask array of shape ``(T, H, W)``.
    """
    if isinstance(video_frames, str):
        if max_frames is not None:
            raise ValueError("max_frames is only supported for frame arrays; slice video files before calling")
        init_input = video_frames
    else:
        if max_frames is not None:
            video_frames = video_frames[:max_frames]
        init_input = [Image.fromarray(f[..., ::-1]) for f in video_frames]  # BGR -> RGB

    model = get_sam3_video_model()
    # confidence=0 disables detection and new-object score thresholds.
    model.score_threshold_detection = float(confidence)
    model.new_det_thresh = float(confidence)

    # SAM3 re-enters its detector both in add_prompt and while advancing the
    # propagation generator.  Keep the entire pass in one autocast scope;
    # wrapping only add_prompt leaves propagation vulnerable to BF16 features
    # entering FP32 mask-decoder convolutions.
    with _sam3_inference_autocast():
        # 1. init_state accepts a video path or list of PIL images.
        inference_state = model.init_state(init_input)

        # 2. Text-only prompt (no initial mask or box).
        model.add_prompt(inference_state, frame_idx=0, text_str=prompt)

        # 3. Propagate across frames inside the autocast scope.
        H = inference_state["orig_height"]
        W = inference_state["orig_width"]
        masks = np.zeros((inference_state["num_frames"], H, W), dtype=bool)
        for frame_idx, out in model.propagate_in_video(inference_state):
            if out is None:
                continue
            # out["out_binary_masks"] has shape (N, H, W); merge all detected objects.
            masks[frame_idx] |= out["out_binary_masks"].any(axis=0)
    return masks


def track_gt(
    video_gt,
    prompt: str = DEFAULT_EEF_PROMPT,
    confidence: float = 0.0,
    max_frames: int | None = None,
) -> np.ndarray:
    """Run text-prompted segmentation on ground-truth frames."""
    return track_masks(video_gt, prompt, confidence, max_frames)


def track_pred(
    video_pred,
    prompt: str = DEFAULT_EEF_PROMPT,
    confidence: float = 0.0,
    max_frames: int | None = None,
) -> np.ndarray:
    """Run text-prompted segmentation on predicted frames."""
    return track_masks(video_pred, prompt, confidence, max_frames)

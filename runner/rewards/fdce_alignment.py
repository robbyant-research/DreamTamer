from __future__ import annotations

from collections.abc import Iterator
import statistics
from typing import Any

import numpy as np


class InvalidFDCE(ValueError):
    """Insufficient foreground or track support for a motion reward."""


def _erode_mask(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    up = np.zeros_like(value)
    down = np.zeros_like(value)
    left = np.zeros_like(value)
    right = np.zeros_like(value)
    up[:-1] = value[1:]
    down[1:] = value[:-1]
    left[:, :-1] = value[:, 1:]
    right[:, 1:] = value[:, :-1]
    return value & up & down & left & right


def _dense_arrays(dense: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(dense, tuple):
        tracks, visibility = dense
    else:
        tracks, visibility = dense.tracks, dense.visibility
    tracks = np.asarray(tracks)
    visibility = np.asarray(visibility)
    if tracks.ndim != 4 or tracks.shape[-1] != 2:
        raise ValueError(f"dense tracks must have shape (T,H,W,2), got {tracks.shape}")
    if visibility.shape != tracks.shape[:3]:
        raise ValueError(
            f"dense visibility must have shape {tracks.shape[:3]}, got {visibility.shape}"
        )
    if visibility.dtype != np.bool_:
        visibility = np.isfinite(visibility) & (visibility >= 0.5)
    return tracks, visibility


def _sample_initial_anchors(
    tracks: np.ndarray,
    visibility: np.ndarray,
    mask: np.ndarray,
    *,
    frame: int,
    k: int,
    seed: int,
) -> np.ndarray:
    height, width = tracks.shape[1:3]
    positions = tracks[frame]
    finite = np.isfinite(positions).all(axis=-1)
    px = np.rint(np.where(finite, positions[..., 0], 0)).astype(np.int64)
    py = np.rint(np.where(finite, positions[..., 1], 0)).astype(np.int64)
    inside = (
        finite
        & visibility[frame]
        & (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
    )
    foreground = np.zeros((height, width), dtype=bool)
    ys, xs = np.nonzero(inside)
    foreground[ys, xs] = mask[py[ys, xs], px[ys, xs]]
    candidates = np.argwhere(foreground)
    if len(candidates) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    count = min(int(k), len(candidates))
    indices = np.random.default_rng(seed).choice(len(candidates), size=count, replace=False)
    return candidates[indices].astype(np.int64, copy=False)


def _sample_tracks(
    tracks: np.ndarray,
    visibility: np.ndarray,
    masks: np.ndarray | None,
    anchors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = anchors[:, 0], anchors[:, 1]
    selected = tracks[:, ys, xs].astype(np.float32)
    selected_visibility = visibility[:, ys, xs].copy()
    height, width = tracks.shape[1:3]
    finite = np.isfinite(selected).all(axis=-1)
    px = np.rint(np.where(finite, selected[..., 0], 0)).astype(np.int64)
    py = np.rint(np.where(finite, selected[..., 1], 0)).astype(np.int64)
    inside = finite & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if masks is None:
        selected_visibility &= inside
        return selected, selected_visibility
    foreground = np.zeros_like(selected_visibility, dtype=bool)
    ti, ni = np.nonzero(inside)
    foreground[ti, ni] = masks[ti, py[ti, ni], px[ti, ni]]
    selected_visibility &= foreground
    return selected, selected_visibility


def sample_reference_fdce_anchors(
    reference_masks: np.ndarray,
    dense_reference: Any,
    *,
    frame: int,
    k: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample source-space anchors from the reference video only.

    The returned ``(y, x)`` coordinates index CoWTracker's frame-0 source
    grid.  Their tracked locations at ``frame`` lie inside the eroded
    reference foreground.  Callers can reuse the exact coordinates for every
    candidate generated from the same condition.
    """

    tracks, visibility = _dense_arrays(dense_reference)
    masks = np.asarray(reference_masks, dtype=bool)
    if masks.ndim != 3:
        raise ValueError(f"reference masks must have shape (T,H,W), got {masks.shape}")
    frame_count = min(len(masks), len(tracks))
    if not 0 <= frame < frame_count - 1:
        raise ValueError(
            f"anchor frame must lie in [0, {max(0, frame_count - 2)}], got {frame}"
        )
    masks = masks[:frame_count]
    tracks = tracks[:frame_count]
    visibility = visibility[:frame_count]
    if masks.shape[1:3] != tracks.shape[1:3]:
        raise ValueError("reference masks and dense tracks must share spatial dimensions")
    eroded = _erode_mask(masks[frame])
    anchors = _sample_initial_anchors(
        tracks,
        visibility,
        eroded,
        frame=frame,
        k=k,
        seed=seed,
    )
    return anchors, {
        "anchor_source": "reference_only",
        "anchor_frame": int(frame),
        "anchor_seed": int(seed),
        "sampled_anchors": int(len(anchors)),
    }


def build_paired_fdce_bundle_from_anchors(
    reference_masks: np.ndarray,
    generated_masks: np.ndarray,
    dense_reference: Any,
    dense_generated: Any,
    *,
    frame: int,
    anchors: np.ndarray,
    generated_foreground_required: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build a point-corresponded FDCE bundle from caller-supplied anchors."""

    reference_tracks, reference_visibility = _dense_arrays(dense_reference)
    generated_tracks, generated_visibility = _dense_arrays(dense_generated)
    reference_masks = np.asarray(reference_masks, dtype=bool)
    generated_masks = np.asarray(generated_masks, dtype=bool)
    if reference_masks.ndim != 3 or generated_masks.ndim != 3:
        raise ValueError(
            "reference and generated masks must both have shape (T,H,W)"
        )
    frame_count = min(
        len(reference_masks),
        len(generated_masks),
        len(reference_tracks),
        len(generated_tracks),
    )
    if not 0 <= frame < frame_count - 1:
        raise ValueError(
            f"anchor frame must lie in [0, {max(0, frame_count - 2)}], got {frame}"
        )
    spatial_shape = reference_tracks.shape[1:3]
    if generated_tracks.shape[1:3] != spatial_shape:
        raise ValueError("reference and generated dense tracks must share spatial dimensions")
    if reference_masks.shape[1:3] != spatial_shape or generated_masks.shape[1:3] != spatial_shape:
        raise ValueError("FDCE masks and dense tracks must share spatial dimensions")
    anchors = np.asarray(anchors, dtype=np.int64)
    if anchors.ndim != 2 or anchors.shape[1:] != (2,):
        raise ValueError(f"anchors must have shape (N,2), got {anchors.shape}")
    if len(anchors) == 0:
        raise ValueError("at least one fixed reference anchor is required")
    height, width = spatial_shape
    if (
        (anchors[:, 0] < 0).any()
        or (anchors[:, 0] >= height).any()
        or (anchors[:, 1] < 0).any()
        or (anchors[:, 1] >= width).any()
    ):
        raise ValueError("fixed reference anchors lie outside the dense-track source grid")

    reference_masks = reference_masks[:frame_count]
    generated_masks = generated_masks[:frame_count]
    sampled_reference, sampled_reference_visibility = _sample_tracks(
        reference_tracks[:frame_count],
        reference_visibility[:frame_count],
        reference_masks,
        anchors,
    )
    sampled_generated, sampled_generated_visibility = _sample_tracks(
        generated_tracks[:frame_count],
        generated_visibility[:frame_count],
        generated_masks if generated_foreground_required else None,
        anchors,
    )
    return {
        "generated_tracks": sampled_generated[frame:],
        "reference_tracks": sampled_reference[frame:],
        "generated_visibility": sampled_generated_visibility[frame:],
        "reference_visibility": sampled_reference_visibility[frame:],
    }, {
        "anchor_source": "reference_only",
        "anchor_frame": int(frame),
        "sampled_anchors": int(len(anchors)),
        "frames_used": int(frame_count - frame),
        "generated_foreground_required": bool(generated_foreground_required),
    }


def compact_fdce_reference(
    reference_masks: np.ndarray,
    dense_reference: Any,
    *,
    frame: int,
    anchors: np.ndarray,
) -> dict[str, Any]:
    """Small GT payload for broadcasting; retain exactly the original sampling."""
    bundle, _ = build_paired_fdce_bundle_from_anchors(
        reference_masks, reference_masks, dense_reference, dense_reference,
        frame=frame, anchors=anchors,
    )
    return {
        "reference_tracks": bundle["reference_tracks"],
        "reference_visibility": bundle["reference_visibility"],
        "spatial_shape": tuple(np.asarray(reference_masks).shape[1:3]),
    }

def build_fdce_bundle_from_compact_reference(
    reference: dict[str, Any],
    dense_generated: Any,
    generated_masks: np.ndarray | None,
    *,
    frame: int,
    anchors: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pair generated tracks with the leader's already-sampled GT tracks."""
    tracks, visibility = _dense_arrays(dense_generated)
    if tuple(tracks.shape[1:3]) != tuple(reference["spatial_shape"]):
        raise ValueError("reference and generated dense tracks must share spatial dimensions")
    if generated_masks is not None:
        generated_masks = np.asarray(generated_masks, dtype=bool)
        if generated_masks.ndim != 3 or generated_masks.shape[1:3] != tracks.shape[1:3]:
            raise ValueError("FDCE masks and dense tracks must share spatial dimensions")
    count = min(len(tracks), frame + len(reference["reference_tracks"]))
    if generated_masks is not None:
        count = min(count, len(generated_masks))
    if not 0 <= frame < count - 1:
        raise ValueError(f"anchor frame must precede a future frame, got {frame}")
    sampled, sampled_visibility = _sample_tracks(
        tracks[:count], visibility[:count],
        None if generated_masks is None else generated_masks[:count],
        np.asarray(anchors, dtype=np.int64),
    )
    used = count - frame
    return {
        "generated_tracks": sampled[frame:],
        "reference_tracks": reference["reference_tracks"][:used],
        "generated_visibility": sampled_visibility[frame:],
        "reference_visibility": reference["reference_visibility"][:used],
    }, {
        "anchor_source": "reference_only", "anchor_frame": int(frame),
        "sampled_anchors": int(len(anchors)), "frames_used": int(used),
        "generated_foreground_required": generated_masks is not None,
    }


def fixed_group_common_fdce_support(
    bundles: list[dict[str, np.ndarray]],
    *,
    min_visible_fraction: float,
    min_common_future_frames: int,
    min_common_tracks: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build one frame/anchor support shared by every rollout in a GRPO group.

    Each bundle must contain the same fixed reference anchors.  A frame/anchor
    pair is retained only when it is finite and visible in the reference and
    in every generated rollout.  The returned mask is therefore safe to reuse
    unchanged when scoring every member of the group.
    """

    if not bundles:
        raise ValueError("at least one fixed-anchor FDCE bundle is required")
    if not 0.0 <= float(min_visible_fraction) <= 1.0:
        raise ValueError("min_visible_fraction must lie in [0, 1]")
    if int(min_common_future_frames) < 1:
        raise ValueError("min_common_future_frames must be positive")
    if int(min_common_tracks) < 1:
        raise ValueError("min_common_tracks must be positive")

    supports = []
    expected_track_shape = None
    for bundle in bundles:
        generated = np.asarray(bundle["generated_tracks"], dtype=np.float64)
        reference = np.asarray(bundle["reference_tracks"], dtype=np.float64)
        generated_visibility = np.asarray(
            bundle["generated_visibility"], dtype=bool
        )
        reference_visibility = np.asarray(
            bundle["reference_visibility"], dtype=bool
        )
        if generated.shape != reference.shape or generated.ndim != 3:
            raise ValueError(
                "fixed-anchor generated/reference tracks must share shape (T,N,2)"
            )
        if generated.shape[-1] != 2:
            raise ValueError("fixed-anchor tracks must end in xy coordinates")
        if generated_visibility.shape != generated.shape[:2] or (
            reference_visibility.shape != reference.shape[:2]
        ):
            raise ValueError("fixed-anchor visibility must match track shape")
        if expected_track_shape is None:
            expected_track_shape = generated.shape
        elif generated.shape != expected_track_shape:
            raise ValueError("all fixed-anchor bundles must share track shape")
        finite = np.isfinite(generated).all(axis=-1) & np.isfinite(reference).all(
            axis=-1
        )
        supports.append(generated_visibility & reference_visibility & finite)

    common = np.logical_and.reduce(supports)
    if common.shape[0] < 2:
        raise ValueError("fixed-anchor FDCE needs an anchor frame and a future frame")
    future_counts = common[1:].sum(axis=0)
    keep = (
        common[0]
        & (common.mean(axis=0) >= float(min_visible_fraction))
        & (future_counts >= int(min_common_future_frames))
    )
    kept_count = int(keep.sum())
    if kept_count < int(min_common_tracks):
        raise InvalidFDCE(
            "fixed GT group-common FDCE retained "
            f"{kept_count} tracks, fewer than required {int(min_common_tracks)}"
        )
    common[:, ~keep] = False
    kept_future_counts = future_counts[keep]
    return common, {
        "support_mode": "group_common_tracks_and_frames",
        "group_size": int(len(bundles)),
        "common_tracks": kept_count,
        "common_frame_anchor_pairs": int(common[1:].sum()),
        "min_common_future_frames": int(kept_future_counts.min()),
        "median_common_future_frames": float(np.median(kept_future_counts)),
    }


def score_fixed_anchor_fdce_on_support(
    bundle: dict[str, np.ndarray],
    support: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Score point-corresponded displacement error on an externally fixed support."""

    generated = np.asarray(bundle["generated_tracks"], dtype=np.float64)
    reference = np.asarray(bundle["reference_tracks"], dtype=np.float64)
    support = np.asarray(support, dtype=bool)
    if generated.shape != reference.shape or generated.ndim != 3:
        raise ValueError("fixed-anchor generated/reference tracks must align")
    if support.shape != generated.shape[:2]:
        raise ValueError("fixed FDCE support does not match track shape")
    keep = support[0] & support[1:].any(axis=0)
    if not keep.any():
        raise InvalidFDCE("fixed FDCE support contains no usable tracks")

    displacement_error = np.linalg.norm(
        (generated - generated[0:1]) - (reference - reference[0:1]),
        axis=-1,
    )
    track_costs = [
        float(displacement_error[1:, index][support[1:, index]].mean())
        for index in np.flatnonzero(keep)
    ]
    score = float(statistics.fmean(track_costs))
    if not np.isfinite(score):
        raise FloatingPointError("fixed-anchor FDCE score is non-finite")
    return score, {
        "matched_tracks": int(keep.sum()),
        "valid_pairs": int(support[1:, keep].sum()),
    }


def iter_temporally_aligned_fdce_bundles(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    dense_gt: Any,
    dense_pred: Any,
    *,
    k: int,
    seed: int,
) -> Iterator[tuple[dict[str, np.ndarray], dict[str, Any]]]:
    """Yield FDCE bundles rebased at frames where both foregrounds are visible.

    CoWTracker's dense field is indexed by frame-0 pixels. For a later anchor
    frame, the selected initial pixels are those whose tracked positions land
    inside that frame's foreground mask. Slicing the resulting tracks at the
    anchor frame makes that frame the FDCE displacement origin.
    """

    gt_tracks, gt_visibility = _dense_arrays(dense_gt)
    pred_tracks, pred_visibility = _dense_arrays(dense_pred)
    gt_masks = np.asarray(gt_masks, dtype=bool)
    pred_masks = np.asarray(pred_masks, dtype=bool)
    if gt_masks.ndim != 3 or pred_masks.ndim != 3:
        raise ValueError(
            f"FDCE masks must have shape (T,H,W), got {gt_masks.shape} and {pred_masks.shape}"
        )
    lengths = (
        len(gt_masks),
        len(pred_masks),
        len(gt_tracks),
        len(pred_tracks),
    )
    frame_count = min(lengths)
    if frame_count < 2:
        return
    gt_masks = gt_masks[:frame_count]
    pred_masks = pred_masks[:frame_count]
    gt_tracks = gt_tracks[:frame_count]
    pred_tracks = pred_tracks[:frame_count]
    gt_visibility = gt_visibility[:frame_count]
    pred_visibility = pred_visibility[:frame_count]
    expected_shape = gt_tracks.shape[1:3]
    if pred_tracks.shape[1:3] != expected_shape:
        raise ValueError("GT and prediction dense tracks must share spatial dimensions")
    if gt_masks.shape[1:3] != expected_shape or pred_masks.shape[1:3] != expected_shape:
        raise ValueError("FDCE masks and dense tracks must share spatial dimensions")

    eroded_gt = np.stack([_erode_mask(frame) for frame in gt_masks])
    eroded_pred = np.stack([_erode_mask(frame) for frame in pred_masks])
    common_frames = np.flatnonzero(
        eroded_gt.reshape(frame_count, -1).any(axis=1)
        & eroded_pred.reshape(frame_count, -1).any(axis=1)
    )
    for frame in common_frames:
        frame = int(frame)
        if frame >= frame_count - 1:
            continue
        gt_anchors = _sample_initial_anchors(
            gt_tracks,
            gt_visibility,
            eroded_gt[frame],
            frame=frame,
            k=k,
            seed=seed,
        )
        pred_anchors = _sample_initial_anchors(
            pred_tracks,
            pred_visibility,
            eroded_pred[frame],
            frame=frame,
            k=k,
            seed=seed,
        )
        if len(gt_anchors) == 0 or len(pred_anchors) == 0:
            continue
        sampled_gt, sampled_gt_visibility = _sample_tracks(
            gt_tracks, gt_visibility, gt_masks, gt_anchors
        )
        sampled_pred, sampled_pred_visibility = _sample_tracks(
            pred_tracks, pred_visibility, pred_masks, pred_anchors
        )
        bundle = {
            "generated_tracks": sampled_pred[frame:],
            "reference_tracks": sampled_gt[frame:],
            "generated_visibility": sampled_pred_visibility[frame:],
            "reference_visibility": sampled_gt_visibility[frame:],
        }
        meta = {
            "fdce_start_frame": frame,
            "fdce_frames_used": frame_count - frame,
            "anchor_count_generated": int(len(pred_anchors)),
            "anchor_count_reference": int(len(gt_anchors)),
            "candidate_common_frames": common_frames.astype(int).tolist(),
        }
        yield bundle, meta

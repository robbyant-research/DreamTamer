"""Persistent GT references and rank-local prediction tracking for group FDCE."""
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .fdce_alignment import (
    InvalidFDCE, sample_reference_fdce_anchors, compact_fdce_reference,
    build_fdce_bundle_from_compact_reference,
    fixed_group_common_fdce_support, score_fixed_anchor_fdce_on_support,
)
from .fdce_cache import GTReferenceCache, extractor_identity
from runner.precision import isolated_reward_precision


class JointReward:
    def __init__(self, visual, config):
        if config["dynamics_weight"] <= 0:
            raise ValueError("Joint training requires a positive dynamics_weight")
        self.visual, self.config = visual, config
        from .attention import install_xformers_sdpa_fallback
        install_xformers_sdpa_fallback()
        from . import cowtracker_tracking, sam_tracking
        from runner.native import VENDOR
        self.tracker, self.segmenter = cowtracker_tracking, sam_tracking
        self.tracker.COWTRACKER_SRC = str(VENDOR / "cowtracker")
        self.tracker.COWTRACKER_CKPT = config["cowtracker_checkpoint"]
        self.segmenter.SAM3_SRC = str(VENDOR / "sam3")
        self.segmenter.SAM3_CKPT = config["sam3_checkpoint"]
        if config["fdce_scale"] <= 0:
            raise ValueError("fdce_scale must be positive")
        self.cache = None
        self.cache_info = {}

    def settings(self):
        cfg = self.config
        return dict(prompt=cfg.get("foreground_prompt", "robot arm"), confidence=.1,
            anchors=cfg.get("anchors", 16), anchor_seed=cfg.get("anchor_seed", 0),
            anchor_frame=cfg.get("anchor_frame", 3),
            anchor_forward_fallback=cfg.get("anchor_forward_fallback", True))

    @torch.no_grad()
    @isolated_reward_precision()
    def _extract_reference(self, gt):
        settings = self.settings()
        masks = self.segmenter.track_gt(gt, settings["prompt"], settings["confidence"])
        if not np.any(masks):
            raise InvalidFDCE("No GT foreground in the reference clip")
        dense = self.tracker.track_dense(gt)
        frame, required = settings["anchor_frame"], settings["anchors"]
        anchors = []
        while frame < len(gt)-1:
            anchors, _ = sample_reference_fdce_anchors(masks, dense, frame=frame,
                k=required, seed=settings["anchor_seed"])
            if len(anchors) == required or not settings["anchor_forward_fallback"]:
                break
            frame += 1
        if len(anchors) != required:
            raise InvalidFDCE(f"GT anchor count {len(anchors)} is fewer than required {required}")
        return dict(anchors=anchors, frame=frame, video_shape=list(gt.shape),
                    compact=compact_fdce_reference(masks, dense, frame=frame, anchors=anchors))

    def prepare_reference(self, condition, shape):
        gt = np.ascontiguousarray(condition["gt"][self.config.get("dynamics_camera", "head")][..., ::-1])
        if gt.shape[1:3] != shape[1:3]:
            import cv2
            gt = np.stack([cv2.resize(frame, tuple(shape[1:3][::-1]), interpolation=cv2.INTER_LINEAR) for frame in gt])
        if tuple(gt.shape) != tuple(shape):
            raise ValueError("Align FDCE videos to the same frame grid first")
        self.cache_info = {}
        if self.cache is None:
            directory = self.config.get("fdce_gt_cache_dir", Path.home() / ".cache/dreamtamer/fdce")
            self.cache = GTReferenceCache(
                directory,
                extractor_identity(self.config),
                warmup=self.config.get("fdce_cache_warmup", True),
            )
        reference, self.cache_info = self.cache.prepare(gt, self.settings(), lambda: self._extract_reference(gt))
        return reference

    @torch.no_grad()
    @isolated_reward_precision()
    def prediction_payload(self, prediction, reference):
        camera = self.config.get("dynamics_camera", "head")
        video = np.ascontiguousarray(prediction[camera][..., ::-1])
        if tuple(video.shape) != tuple(reference["video_shape"]):
            raise ValueError("Align FDCE videos to the same frame grid first")
        generated = self.tracker.track_dense(video)
        bundle, _ = build_fdce_bundle_from_compact_reference(reference["compact"], generated, None,
            frame=reference["frame"], anchors=reference["anchors"])
        return {k: bundle[k] for k in ("generated_tracks", "generated_visibility")}

    def reduce_errors(self, reference, payloads):
        bundles = [dict(payload, reference_tracks=reference["compact"]["reference_tracks"],
                        reference_visibility=reference["compact"]["reference_visibility"]) for payload in payloads]
        support, _ = fixed_group_common_fdce_support(bundles,
            min_visible_fraction=self.config.get("min_visible_fraction", .8),
            min_common_future_frames=1, min_common_tracks=self.config.get("min_common_tracks", 4))
        return [score_fixed_anchor_fdce_on_support(bundle, support)[0] for bundle in bundles]

    def errors(self, condition, predictions):
        """Independent evaluation cases use the same cache and compact extraction."""
        camera = self.config.get("dynamics_camera", "head")
        reference = self.prepare_reference(condition, predictions[0][camera].shape)
        return self.reduce_errors(reference, [self.prediction_payload(p, reference) for p in predictions])

    @torch.no_grad()
    @isolated_reward_precision()
    def score_group(self, condition, local_predictions):
        """All ranks call with their local (global branch ID, prediction) pairs."""
        group = getattr(self, "group", None)
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        world = dist.get_world_size(group) if dist.is_initialized() else 1
        packet = [None]
        if rank == 0:
            try:
                camera = self.config.get("dynamics_camera", "head")
                reference = self.prepare_reference(condition, local_predictions[0][1][camera].shape)
                packet[0] = dict(reference=reference, cache=self.cache_info)
            except InvalidFDCE as exc:
                packet[0] = dict(invalid=str(exc))
            except Exception as exc:
                packet[0] = dict(error=f"{type(exc).__name__}: {exc}")
        if world > 1:
            leader = dist.get_global_rank(group, 0) if group is not None else 0
            dist.broadcast_object_list(packet, src=leader, group=group)
        if "invalid" in packet[0]:
            raise InvalidFDCE(packet[0]["invalid"])
        if "error" in packet[0]:
            raise ValueError(packet[0]["error"])
        reference, self.cache_info = packet[0]["reference"], packet[0]["cache"]
        try:
            rows = [(index, self.prediction_payload(prediction, reference),
                     float(self.visual(condition, prediction))) for index, prediction in local_predictions]
            local = dict(rows=rows)
        except Exception as exc:
            local = dict(error=f"{type(exc).__name__}: {exc}")
        shards = [local]
        if world > 1:
            shards = [None] * world
            dist.all_gather_object(shards, local, group=group)
        for shard in shards:
            if "error" in shard:
                raise ValueError(shard["error"])
        rows = sorted((row for shard in shards for row in shard["rows"]), key=lambda row: row[0])
        if [index for index, _, _ in rows] != list(range(len(rows))):
            raise ValueError("Expected exactly one payload per global branch ID")
        errors = self.reduce_errors(reference, [payload for _, payload, _ in rows])
        return [self.combine(visual, error) for (_, _, visual), error in zip(rows, errors)]

    def validation_fdce(self, condition, prediction):
        """Use GT-defined support so a failed prediction cannot drop a case."""
        from runner.paper_metrics import fdce_ma
        camera = self.config.get("dynamics_camera", "head")
        try:
            ref = self.prepare_reference(condition, prediction[camera].shape)
        except InvalidFDCE:
            return 100., True
        error, pairs = fdce_ma(ref["compact"], self.prediction_payload(prediction, ref))
        return error, pairs == 0

    def validation_score(self, condition, prediction):
        error, unsupported = self.validation_fdce(condition, prediction)
        return self.combine(self.visual(condition, prediction), error), unsupported

    def combine(self, visual, error):
        w = self.config["dynamics_weight"]
        v = self.config.get("visual_weight", 1-w)
        if w < 0 or v < 0 or w+v <= 0:
            raise ValueError("Invalid raw reward mixture weights")
        dynamics = 1 - np.clip(error / self.config["fdce_scale"], 0, 1)
        return float((v * visual + w * dynamics) / (v + w))

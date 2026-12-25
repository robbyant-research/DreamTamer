"""Shared visual reward, preserving raw values for downside credit."""
from .video_metrics import LPIPSMetric, compute_lpips_geometry_from_frames


class VisualReward:
    def __init__(self, config, *, metric=None):
        self.config = config
        self.metric = metric if metric is not None else LPIPSMetric(
            device=config.get("device", "cuda"),
            precision=config.get("precision", "fp32"),
            trunk_checkpoint=config.get("lpips_trunk_checkpoint"))

    def metrics(self, condition, prediction):
        cfg = self.config
        return compute_lpips_geometry_from_frames(
            condition["gt"], prediction, metric=self.metric,
            cameras=cfg["cameras"], future_start=cfg["future_start"],
            future_end=cfg["future_end"], mean_weight=cfg.get("mean_weight", .6),
            worst_weight=cfg.get("worst_weight", .4),
            batch_size=cfg.get("batch_size", 4), reward_mode=cfg.get("mode", "lpips"))

    def __call__(self, condition, prediction):
        return self.metrics(condition, prediction).reward

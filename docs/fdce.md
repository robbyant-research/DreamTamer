# FDCE motion reward

FDCE compares foreground displacement using fixed GT anchors. Genie and DreamDojo score the head view.

## Setup

Set `SAM3_CHECKPOINT` and `COWTRACKER_CHECKPOINT`, then choose a writable GT cache directory in the training config.

```yaml
reward:
  fdce_gt_cache_dir: ~/.cache/dreamtamer/fdce
```

Use a shared path to reuse references across nodes. References are created as training encounters each window.

## Scoring

The group leader runs GT segmentation and tracking, selects anchors and shares the compact reference. Each rank tracks its own predictions. The group exchanges sampled trajectories, visibility and scalar visual rewards to compute rewards on common support.

A cached reference contains anchors, GT tracks and visibility. Its key includes the GT content, extraction settings, cache version and model weights. Changing those inputs creates a new entry. Invalid GT references are excluded from the cache.

Training and evaluation record cache hits and extraction timings in `fdce_gt_cache` metadata. Keep model weight files unchanged during a run.

The training group needs 16 GT anchors and at least four shared tracks with 80% visibility. If support is insufficient, the group draws a replacement condition. The training log records each rejected ID and reason in `invalid_fdce`. Only valid groups contribute to the update. A slot allows up to 16 replacements.

Checkpoint selection keeps the entire validation panel. It scores each prediction on GT support, charging 100 pixels for a lost point and 100 for a window without usable GT. The validation log counts predictions without GT support. Training-time validation uses native frames. Main-table evaluation uses the archived video encoding protocol.

The [paper evaluator](paper-evaluation.md) uses its recorded missing-aware FDCE protocol.

# Genie Envisioner inference

Replay recorded poses from a three-view initial observation.

| Case | Task | Head-view first frame |
|---|---|---|
| `task_352_episode_659732_start_000665` | Open the fridge to get food | ![Fridge example](task_352_episode_659732_start_000665/head_color/0.png) |
| `task_362_episode_726892_start_000355` | Fold shorts | ![Shorts example](task_362_episode_726892_start_000355/head_color/0.png) |

## Run

Activate the [shared environment](../../docs/setup.md#gpu-environment), download the [model weights](../../docs/setup.md#model-preparation), and run from the repository root.

```bash
export GENIE_CHECKPOINT_ROOT=/path/to/native_genie_checkpoints
export DREAMTAMER_CHECKPOINT=/path/to/policy.pt

python examples/genie/infer.py --case task_352_episode_659732_start_000665 --output outputs/genie_base
python examples/genie/infer.py --case task_352_episode_659732_start_000665 \
  --checkpoint "$DREAMTAMER_CHECKPOINT" --output outputs/genie_trained
python examples/compare.py --base outputs/genie_base \
  --trained outputs/genie_trained --output outputs/genie_comparison.mp4
```

Change `--case` to replay the second example, or pass `--seed` to override the default seed. Rerunning writes to `--output` directly.

## Generated results

| Case | Three-view comparison |
|---|---|
| Open the fridge | [Play comparison](task_352_episode_659732_start_000665/videos/comparison.mp4) |
| Fold shorts | [Play comparison](task_362_episode_726892_start_000355/videos/comparison.mp4) |

The comparison places the base model above DreamTamer. Views run left to right in head, left-wrist and right-wrist order.

## Inputs and rollout

Each case includes three first frames, `[204, 16]` pose conditions and camera calibration. Pose columns are left XYZ, quaternion XYZW and gripper, followed by the right-hand equivalents. Positions are in metres and grippers retain raw source values. The runner repeats the first image into four history slots and generates eight 25-frame chunks, yielding 204 frames at 30 FPS. Later chunks use four uniformly selected frames from the generated prefix and matching pose/camera rows. The paper gallery uses four recorded initial frames.

`source.json` records input provenance. Each generated output includes individual view videos and `inference.json` with checkpoint, input and sampling metadata. Source dataset terms apply to the example inputs.

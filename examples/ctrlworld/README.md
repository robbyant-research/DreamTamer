# Ctrl-World inference

Replay recorded pose trajectories using the official Ctrl-World backbone.

| Case | Paper example | Wrist first frame |
|---|---|---|
| `droid_b89bf1b3_anchor_3` | Tissue manipulation (DROID) | ![Tissue example](droid_b89bf1b3_anchor_3/wrist.png) |
| `roboarena_81a85b7c_F` | Put food on a plate (RoboArena) | ![Food on plate](roboarena_81a85b7c_F/wrist.png) |

## Run

Activate the [shared environment](../../docs/setup.md#gpu-environment), download the [model weights](../../docs/setup.md#model-preparation), and run from the repository root.

```bash
export SVD_MODEL_PATH=/path/to/stable-video-diffusion-img2vid
export CLIP_MODEL_PATH=/path/to/clip-vit-base-patch32
export CTRLWORLD_CHECKPOINT=/path/to/checkpoint-10000.pt
export DREAMTAMER_CHECKPOINT=/path/to/policy.pt

python examples/ctrlworld/infer.py --case droid_b89bf1b3_anchor_3 --output outputs/ctrlworld_base
python examples/ctrlworld/infer.py --case droid_b89bf1b3_anchor_3 \
  --checkpoint "$DREAMTAMER_CHECKPOINT" --output outputs/ctrlworld_trained
python examples/compare.py --base outputs/ctrlworld_base \
  --trained outputs/ctrlworld_trained --output outputs/ctrlworld_comparison.mp4
```

Change `--case` to replay the second example, or pass `--seed` to override the default seed. Rerunning writes to `--output` directly.

## Generated results

| Case | Three-view comparison |
|---|---|
| DROID tissue | [Play comparison](droid_b89bf1b3_anchor_3/videos/comparison.mp4) |
| RoboArena food / plate | [Play comparison](roboarena_81a85b7c_F/videos/comparison.mp4) |

The comparison places the base model above DreamTamer. Views run left to right in external-1, external-2 and wrist order.

## Inputs and rollout

Each case includes three first images and `[T, 7]` conditions containing Cartesian XYZ, Euler XYZ and gripper position. The runner applies policy-specific bounds from `normalization.json` and uses 50 Euler steps per chunk. The DROID example has 57 frames at 5 FPS across 14 interactions. RoboArena has 111 frames at 10 FPS across 28 interactions. Both continue from generated latent history. The DROID example retains the historical video/state mapping and freshly encodes the archived first RGB frames. Its mapping differs from the aligned evaluation index. The bundled videos use the selected policy. The original DROID figure used an earlier checkpoint.

`source.json` records input provenance. Each generated output includes individual view videos and `inference.json` with checkpoint, input and sampling metadata. Source dataset terms apply to the example inputs.

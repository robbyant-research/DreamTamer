# DreamDojo inference

Replay the paper’s AgiBot trajectories from a head-view first frame.

| Case | Paper example | First frame |
|---|---|---|
| `task_375_episode_667783_start_001200` | Tea-bag pickup (AgiBot) | ![Tea-bag pickup](task_375_episode_667783_start_001200/head.png) |
| `task_354_episode_659254_start_000350` | Package in shopping cart (AgiBot) | ![Shopping cart](task_354_episode_659254_start_000350/head.png) |

## Run

Activate the [shared environment](../../docs/setup.md#gpu-environment), download the [model weights](../../docs/setup.md#model-preparation), and run from the repository root.

```bash
export DREAMDOJO_CHECKPOINT=/path/to/model_ema_bf16.pt
export DREAMTAMER_CHECKPOINT=/path/to/policy.pt

python examples/dreamdojo/infer.py --case task_375_episode_667783_start_001200 --output outputs/dreamdojo_base
python examples/dreamdojo/infer.py --case task_375_episode_667783_start_001200 \
  --checkpoint "$DREAMTAMER_CHECKPOINT" --output outputs/dreamdojo_trained
python examples/compare.py --base outputs/dreamdojo_base \
  --trained outputs/dreamdojo_trained --output outputs/dreamdojo_comparison.mp4
```

Change `--case` to replay the second example, or pass `--seed` to override the default seed. Rerunning writes to `--output` directly.

## Generated results

| Case | Comparison |
|---|---|
| Tea-bag pickup | [Play comparison](task_375_episode_667783_start_001200/videos/comparison.mp4) |
| Shopping cart | [Play comparison](task_354_episode_659254_start_000350/videos/comparison.mp4) |

The comparison places the base model above DreamTamer.

## Inputs and rollout

Each case includes a head-view first frame and `[48, 384]` action conditions from the official AgiBot reader. Normalized four-frame action differences occupy columns 147–168, and the initial 20D state occupies columns 0–19 of the first row. Four native 35-step UniPC chunks produce 49 frames at 7.5 FPS. Each chunk continues from the previous generated final RGB frame. The shopping-cart example repeats endpoint actions where the source ends. Both bundled examples use the same DreamTamer checkpoint. The tea-bag figure in the paper used an earlier checkpoint.

`source.json` records input provenance. Each generated output includes individual view videos and `inference.json` with checkpoint, input and sampling metadata. Source dataset terms apply to the example inputs.

# Paper evaluation

Evaluate base and trained policies on the same windows and four seeds. DROID also includes PersistWorld.

## Prepare

Use the [shared environment](setup.md#gpu-environment) and [model weights](setup.md#model-preparation). Prepare these inputs using the [split guide](../splits/README.md).

| Input | Contents |
|---|---|
| AgiBot root | Episode videos, actions, camera calibration and indexed Parquet delivery |
| AgiBot panels | The bundled `splits/short_ids.txt` and `splits/long_ids.txt` define the paper evaluation windows (override with `--panels DIR`). |
| DROID root | Aligned annotations, SVD latents and `dataset_meta_info/droid/` |
| Policies | Selected DreamTamer policies for Genie, DreamDojo and Ctrl-World, plus the official merged PersistWorld weights |

## Run

```bash
python paper_eval.py --backend genie --data "$AGIBOT_ROOT" \
  --checkpoint "$GENIE_POLICY" --gpus 8 --output eval/paper-genie

python paper_eval.py --backend dreamdojo --data "$AGIBOT_ROOT" \
  --checkpoint "$DREAMDOJO_POLICY" --gpus 8 --output eval/paper-dreamdojo

python paper_eval.py --backend ctrlworld --data "$ALIGNED_DROID_ROOT" \
  --checkpoint "$CTRLWORLD_POLICY" --persistworld "$PERSISTWORLD_RELEASE" \
  --gpus 8 --output eval/paper-droid
```

Each command writes per-seed scores and main-table JSON and Markdown files. For short evaluation only, add `--horizon short`. To use a custom panel directory, pass `--panels DIR` with `DIR/short_ids.txt` or `DIR/long_ids.txt`. To aggregate existing shards, add `--report-only` with the same output and panel selection.

## Rollouts and metrics

| Model | Short | Long |
|---|---|---|
| Genie | Four observed + 25 predicted frames | Four autoregressive chunks, 104 frames total |
| DreamDojo | 13 frames | 49 frames |
| Ctrl-World / PersistWorld | 14 interactions, 57 frames | Same DROID panel |

Genie selects four history frames from each generated prefix. DreamDojo uses native action conditioning. DROID policies receive the same physical state trajectory with their corresponding training normalization bounds. Use `--prep` for archived Genie conditioning images and calibration, or let the evaluator prepare them from raw data.

The lowest camera-mean SSIM + PSNR/32 − LPIPS selects the worst visual seed. Variance uses `ddof=1`. Wrist and external rows average per-camera statistics.

FDCE uses the native head-view export, GT-only support and the recorded H.264 settings. Missing prediction points receive 100 pixels. GT references without support give all four seeds 100. Worst FDCE is the largest error across seeds. Use `--references DIR` to reuse archived GT references under `DIR/<backend>_<horizon>/<case>.npz`; missing entries are computed automatically.

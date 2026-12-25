# Setup and training

Run commands from the repository root.

## GPU environment

Use Linux with a CUDA GPU, Python 3.12, PyTorch, torchvision and matching Transformer Engine and FlashAttention builds.

```bash
uv venv --python python3.12 --system-site-packages --seed .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Model preparation

Download the native weights and set the paths for your backbone.

| Backbone | Configuration | Required assets |
|---|---|---|
| Genie Envisioner / GE-Sim | `configs/rl/genie.yaml` | `GENIE_CHECKPOINT_ROOT`, containing `Cosmos-Predict2-2B-Video2World/` and `gesim/ge_sim_cosmos_v0.1.safetensors` |
| DreamDojo AgiBot 2B | `configs/rl/dreamdojo.yaml` | `DREAMDOJO_CHECKPOINT`, the AgiBot post-trained 2B EMA checkpoint, and the compatible Cosmos supporting weights in the Hugging Face cache |
| Ctrl-World | `configs/rl/ctrlworld.yaml` | `SVD_MODEL_PATH`, `CLIP_MODEL_PATH` and `CTRLWORLD_CHECKPOINT` for the native SVD directory, CLIP directory and pretrained Ctrl-World state dict |

Genie paths are configured in `configs/cosmos_model/genie_cosmos.yaml`. DreamDojo also needs its compatible Cosmos supporting weights in the Hugging Face cache. Set `DREAMDOJO_TEXT_CACHE` to reuse an empty-prompt embedding.

For motion scoring, set `SAM3_CHECKPOINT` and `COWTRACKER_CHECKPOINT`. LPIPS downloads its AlexNet weights on first use or reads them from the PyTorch cache. Released DreamTamer adapter checkpoints are hosted on Hugging Face at [Robbyant-Research/DreamTamer](https://huggingface.co/Robbyant-Research/DreamTamer).

## Data preparation

Download the source datasets listed in the [split guide](../splits/README.md), then prepare local manifests.

```bash
export AGIBOT_RAW=/path/to/agibot
export GENIE_CONDITIONS=/path/to/genie_conditions
export DROID_ALIGNED=/path/to/aligned_droid

python prepare_data.py --backend dreamdojo --split eval \
  --root "$AGIBOT_RAW" --output local/dreamdojo_eval.json
python prepare_data.py --backend genie --split eval \
  --raw-genie "$AGIBOT_RAW" --root "$GENIE_CONDITIONS" --output local/genie_eval.json
python prepare_data.py --backend ctrlworld --split eval \
  --root "$DROID_ALIGNED" --output local/ctrlworld_eval.json
```

For existing Genie conditions, omit `--raw-genie`. AgiBot Alpha uses episode HDF5, calibration and MP4 files. Beta uses the bundled `splits/agibot_beta.jsonl` for the original Parquet and video layout. If you repacked the shards, provide a matching `processed/manifest.jsonl` under the raw root; it takes precedence. Prepare DROID latents and aligned annotations using the [DROID guide](../scripts/droid/README.md).

Use `--split train` to prepare training data. AgiBot defaults to [the released training IDs](../splits/train_ids.txt). A local `train_ids.txt` under `--root` overrides them. For the released list DreamDojo excludes four windows from episode `task_360_episode_672797`. DROID reads `dataset_meta_info/droid/train_sample.json`. An explicit `--index` selects training condition IDs or DROID case keys. By default the preparer rejects training lists that overlap evaluation episodes (pass `--allow-overlap` to disable this check for custom debugging splits).

```bash
python prepare_data.py --backend genie --split train \
  --raw-genie "$AGIBOT_RAW" --root "$GENIE_CONDITIONS" --output local/genie_train.json
```

Rerunning preparation overwrites the output manifest at `--output`.

## Training

Select the backbone config and its prepared manifest.

```bash
export TRAIN_MANIFEST="$PWD/local/genie_train.json"
export VAL_MANIFEST="$PWD/local/genie_eval.json"
torchrun --standalone --nproc_per_node=8 main.py --mode train \
  --config_file configs/rl/genie.yaml --output runs/genie
```

Set both manifests and the config file for the chosen backbone. You can pass `--downside-scale` on the command line or set `training.downside_scale` in the YAML config. Helper launch scripts are provided in `scripts/train_single_node.sh` and `scripts/train_multi_node.sh`. Genie and DreamDojo use Adam (`training.optimizer: adam`, or `adamw`) and Ctrl-World uses Muon (`training.optimizer: muon`) with zero weight decay. With 32 GPUs, four groups run in parallel. Each group splits 16 branches over eight GPUs. For a 16-condition batch we accumulate four rounds before one optimizer update.

For inference, export only the backend name and trainable parameters. Keep the full training checkpoint to resume training.

```bash
python scripts/export_policy.py runs/genie/best.pt --output runs/genie/policy.pt
```

| Backbone | Timestep sampling | Reward |
|---|---|---|
| Genie Envisioner | Fixed calibrated distribution over steps 0–6 of 15 | 0.6 head motion + 0.4 multiview visual |
| DreamDojo | Fixed calibrated distribution over steps 0–25 of 35 | 0.6 head FDCE + 0.4 (SSIM + PSNR/32 − LPIPS) on the final chunk |
| Ctrl-World | Fixed calibrated distribution over steps 0–43 of 50 | Three-view mean visual reward |

Sample one step per condition. The sampling probabilities stay fixed throughout training. For centered rewards `d = R − mean(R)` within each condition, the release uses

```text
A = clip(downside_scale × [d − λ × min(d, 0)²], −c, c)
```

with `c = training.advantage_clip` (default `5.0`). Each backbone config sets `training.downside_scale` to match its empirical group reward dispersion (`150` for Genie, `200` for DreamDojo, `500` for Ctrl-World; pass `--downside-scale` on the CLI to override). When adapting to a new world model or reward, set `downside_scale ≈ 1 / median(group_reward_std)` together with `advantage_clip = 5.0`. See [timestep calibration](calibration.md) and [FDCE scoring](fdce.md).

Every **50 optimizer steps**, evaluate 64 evenly spaced conditions from the validation manifest at four fixed seeds each and save a periodic checkpoint (`training.save_every: 50`). Genie and DreamDojo predict a short window. Ctrl-World predicts one interaction. The mean validation reward selects `best.pt`. The file is updated only on improvement. `validation.jsonl` records the scores, best step and support counts. Ctrl-World runs up to 7,200 updates of 64 branches each, equivalent to 1,800 steps of 256 branches.

Resume from a checkpoint in a fresh or existing output directory. Schedule and optimizer settings such as `max_steps`, `save_every`, or `learning_rate` can be changed on resume, and the configured learning rate takes effect immediately. Set `training.verify_replay: true` when debugging to re-check frozen-policy log probabilities before each update.

```bash
torchrun --standalone --nproc_per_node=8 main.py --mode train \
  --config_file configs/rl/genie.yaml \
  --resume runs/genie/step_000100.pt --output runs/genie
```

A resumed run keeps the best score and step when the validation protocol is unchanged, and resets best tracking if the validation manifest, panel, seeds, or reward scoring changed. If it has not yet improved in a new output directory, the previous best weights remain in the original directory. Published curves use their original logging cadence.

## Evaluation

Use [paper evaluation](paper-evaluation.md) (`paper_eval.py`) to run paired four-seed evaluation for Genie Envisioner, DreamDojo, and Ctrl-World.

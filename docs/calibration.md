# Variance-initialized timestep distribution

DreamTamer computes a fixed timestep sampling distribution from base-model branch reward variance over a 64-sample training panel (no optimizer updates).

## Unified 64-sample calibration (Genie, DreamDojo, Ctrl-World)

Run `calibrate.py collect` with any backbone config (`configs/rl/genie.yaml`, `configs/rl/dreamdojo.yaml`, or `configs/rl/ctrlworld.yaml`) via `torchrun` (recommended on multi-GPU nodes) or standalone workers:

```bash
# Single-node 8-GPU calibration (writes local/calibration_dreamdojo/prior.json)
torchrun --standalone --nproc_per_node=8 calibrate.py collect \
  --config_file configs/rl/dreamdojo.yaml \
  --manifest "$TRAIN_MANIFEST" \
  --cases 64 --branches 3 --cutoff 0.1 \
  --output local/calibration_dreamdojo

# Same command works for Genie or Ctrl-World (optionally writing directly to a config):
torchrun --standalone --nproc_per_node=8 calibrate.py collect \
  --config_file configs/rl/genie.yaml \
  --manifest "$TRAIN_MANIFEST" \
  --cases 64 --branches 3 --cutoff 0.1 \
  --output local/calibration_genie \
  --update-config configs/rl/genie.yaml
```

For manual multi-process or multi-node launches without `torchrun`, pass `--worker` and `--workers` per GPU, then reduce all worker files:

```bash
python calibrate.py collect --config_file configs/rl/dreamdojo.yaml \
  --manifest "$TRAIN_MANIFEST" --output local/calibration --worker 0 --workers 8
# ...
python calibrate.py reduce local/calibration/worker_*.jsonl \
  --cutoff 0.1 --output local/prior.json
```

### How it works

1. **Panel selection (`--cases 64`)**: For AgiBot (`genie`, `dreamdojo`), selects 64 training windows across all 33 tasks (at most one window per physical episode, excluding corrupted `task_360_episode_672797`). For DROID (`ctrlworld`), selects 64 distinct episodes across prefixes 0–9.
2. **Shared-prefix branching (`--branches 3`)**: For each condition, runs one deterministic base-model prefix pass and branches `B` times at every denoising step `t`, finishing each branch with the deterministic suffix.
3. **Dispersion & cutoff (`--cutoff 0.1`)**: Scores each branch with `VisualReward` (or joint visual + FDCE reward when `--use-joint-reward` is set), computes within-condition population standard deviation across branches, averages over the 64 cases, keeps the contiguous prefix through the last step reaching `cutoff × peak`, and normalizes the masses into `sampling.indices` and `sampling.probabilities`.

## Published priors

- **DreamDojo**: 64 cases × 35 steps × 3 branches = 6,720 rewards (16 cases at each horizon of 1–4 chunks) with head-view visual reward (`SSIM + PSNR/32 − LPIPS`, frames 4–12) and `cutoff=0.1`. Retains steps 0–25 with endpoint probabilities of 10.7117% and 1.1843%.
- **Genie Envisioner**: Reconstruct the archived seven-step pilot prior with `python calibrate.py genie`, or recompute a fresh 64-sample prior directly on the 15-step grid with `calibrate.py collect --config_file configs/rl/genie.yaml`.
- **Ctrl-World**: 64 distinct DROID episodes (prefixes 0–9) × 50 steps × 3 branches = 9,600 rewards with three-view visual reward (`SSIM + PSNR/32 − LPIPS`, frames 0–4) and `cutoff=0.1`. Retains steps 0–43 (truncating steps 44–49 below `0.1 × peak`), with probabilities from 2.83% (step 0) / 3.32% (peak at step 22) down to 0.41% (step 43). Recompute with `calibrate.py collect --config_file configs/rl/ctrlworld.yaml`.

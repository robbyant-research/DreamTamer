# Prepare DROID from Hugging Face

For training and validation, start with the public [DROID LeRobot v2.1 dataset](https://huggingface.co/datasets/cadene/droid_1.0.1). As in [Ctrl-World](https://github.com/Robert-gyj/Ctrl-World/blob/main/dataset_example/extract_latent.py), episodes ending in 99 form the validation split. Use the measured Cartesian pose and gripper from the observation columns. The three views are exterior 1, exterior 2 and wrist.

Run from the repository root with the native SVD weights in `SVD_MODEL_PATH`.

```bash
export DROID_RAW=/path/to/droid_1.0.1
export DROID_CACHE=/path/to/droid_cache
hf download cadene/droid_1.0.1 --repo-type dataset \
  --revision 56b622ac23335c2bb5909e1e3c72416033c65acf \
  --include 'meta/**' 'data/**' 'videos/**' --local-dir "$DROID_RAW"

torchrun --standalone --nproc_per_node=8 scripts/droid/prepare_droid_latents.py extract \
  --raw "$DROID_RAW" --cache "$DROID_CACHE" --svd "$SVD_MODEL_PATH"
python scripts/droid/prepare_droid_latents.py finalize \
  --raw "$DROID_RAW" --cache "$DROID_CACHE" --svd "$SVD_MODEL_PATH"

export TRAIN_MANIFEST="$PWD/local/ctrlworld_train.json"
export VAL_MANIFEST="$PWD/local/ctrlworld_eval.json"
python prepare_data.py --backend ctrlworld --split train --root "$DROID_CACHE" --output "$TRAIN_MANIFEST"
python prepare_data.py --backend ctrlworld --split eval --root "$DROID_CACHE" --output "$VAL_MANIFEST"
```

The extractor samples every third frame at 15 Hz, resizes to 192 × 320, and encodes each view with SVD. It uses `splits/droid_official_action_stat.json` by default. Pass the same `--stat` path at extraction and finalization to use other bounds. Windows include six history frames and span 41 frames for training or 57 for evaluation. The first anchor is frame 6. For a small test use a separate cache and pass `--episode-ids` with long episodes from both splits to both commands.

Use this validation manifest for `VAL_MANIFEST` during training. The 256-window paper panel (`splits/ctrlworld.jsonl`) uses a separate aligned split; keep its evaluation separate from models trained on the public modulo split, which includes some of those episodes.

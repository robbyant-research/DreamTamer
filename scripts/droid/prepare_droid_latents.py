#!/usr/bin/env python3
"""Prepare LeRobot DROID for the Ctrl-World train/eval readers.

Never reuse RLDS caches. Preserve delivered splits (or the official modulo split
for raw LeRobot); use observed Cartesian pose + gripper as conditioning.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random

VIEWS = ("exterior_1_left", "exterior_2_left", "wrist_left")


class InvalidVideo(ValueError):
    """An episode cannot be aligned safely with its original action timeline."""


def decode_video(reader, path, expected_frames):
    try:
        frames = reader(str(path))
    except (ValueError, RuntimeError) as error:
        raise InvalidVideo(f"Decoder failure: {error}") from error
    if len(frames) != expected_frames:
        raise InvalidVideo(f"Expected {expected_frames} frames, decoded {len(frames)}")
    return frames


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def split_for(episode_id):
    return "val" if episode_id % 100 == 99 else "train"


def source(raw):
    if (raw / "prepared/manifest_audit.json").is_file():
        info = read_json(raw / "prepared/manifest_audit.json")
        if info["contract"] != "droid_public_history_v1" or info["fps"] != 15:
            raise ValueError("Unsupported prepared DROID contract")
        episodes = [json.loads(line) for line in (raw / "prepared/episodes.jsonl").read_text().splitlines()]
        if len(episodes) != info["accepted_episodes"] or len({e['episode_index'] for e in episodes}) != len(episodes):
            raise ValueError("Incomplete/duplicate prepared episode manifest")
        if any(e["split"] not in ("train", "val") for e in episodes):
            raise ValueError("Invalid prepared split")
        return info, sorted(episodes, key=lambda e: e["episode_index"])
    info = read_json(raw / "meta/info.json")
    if not str(info.get("codebase_version", "")).startswith("v2"):
        raise ValueError("Expected LeRobot v2 episode parquet + MP4 layout; inspect the source first")
    if float(info["fps"]) != 15:
        raise ValueError("Expected 15 Hz DROID for fixed stride-3 / 5 Hz processing")
    episodes = [json.loads(line) for line in (raw / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    ids = [int(e["episode_index"]) for e in episodes]
    if len(set(ids)) != len(ids) or len(ids) != info["total_episodes"]:
        raise ValueError("Episode manifest is duplicate/incomplete")
    return info, sorted([{**e, "split": split_for(e["episode_index"])} for e in episodes], key=lambda e: e["episode_index"])


def paths(raw, info, episode_id):
    values = dict(episode_index=episode_id, episode_chunk=episode_id // info.get("chunks_size", 1000))
    data = raw / info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet").format(**values)
    pattern = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    videos = [raw / pattern.format(**values, video_key=f"observation.images.{view}") for view in VIEWS]
    return data, videos


def signature(args):
    prepared = (args.raw / "prepared/manifest_audit.json").is_file()
    return dict(format="droid_public_history_v1" if prepared else "lerobot-v2", raw=str(args.raw.resolve()),
                info_sha256=hashlib.sha256((args.raw / ("prepared/manifest_audit.json" if prepared else "meta/info.json")).read_bytes()).hexdigest(),
                episodes_sha256=hashlib.sha256((args.raw / ("prepared/episodes.jsonl" if prepared else "meta/episodes.jsonl")).read_bytes()).hexdigest(),
                svd=str(args.svd.resolve()), stat_sha256=hashlib.sha256(args.stat.read_bytes()).hexdigest(),
                split="prepared episode split" if prepared else "episode_index%100==99", rgb_skip=3, size=[192, 320],
                seed=args.seed, episode_ids=sorted(args.episode_ids or []),
                train_frames=41, eval_frames=57)


def extract(args, info, episodes):
    import mediapy
    import numpy as np
    import pandas as pd
    import torch
    from diffusers import AutoencoderKLTemporalDecoder

    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = f"cuda:{os.getenv('LOCAL_RANK', '0')}"
    torch.cuda.set_device(device)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(str(args.svd), subfolder="vae").to(device).eval()
    for episode in episodes[rank::world]:
        eid = int(episode["episode_index"])
        rejection = args.cache / "rejected_episodes" / f"{eid}.json"
        if rejection.is_file():
            print(f"rank={rank} rejected_episode={eid} previously_recorded=true", flush=True)
            continue
        split = episode["split"]
        root = args.cache / "droid"
        ann = root / "annotation" / split / f"{eid}.json"
        latent_paths = [root / "latent_videos" / split / str(eid) / f"{v}.pt" for v in range(3)]
        have_latents = all(p.is_file() for p in latent_paths)
        if have_latents and (ann.is_file() or args.latents_only):
            continue
        if info.get("contract") == "droid_public_history_v1":
            # The delivered states/actions are 8D, not the 7D observed EEF
            # conditioning expected by Ctrl-World. Read exact source columns;
            # never slice the prepared vectors or substitute an unverified FK.
            filename = f"data/chunk-{eid // 1000:03d}/episode_{eid:06d}.parquet"
            parquet = args.parquet_root / filename
            if not args.latents_only and not parquet.is_file() and args.download_parquet:
                from huggingface_hub import hf_hub_download
                parquet = Path(hf_hub_download(repo_id=info["source_repo"], repo_type="dataset",
                               revision=info["source_revision"], filename=filename,
                               local_dir=str(args.parquet_root)))
            if not args.latents_only and not parquet.is_file():
                raise FileNotFoundError(f"Missing original Cartesian observations: {parquet}. Supply --parquet-root or --download-parquet")
            videos = [args.raw / episode["videos"][view] for view in ("ext1", "ext2", "wrist")]
        else:
            parquet, videos = paths(args.raw, info, eid)
        n = episode["length"]
        missing = [path for path in videos if not path.is_file()]
        if missing and not have_latents:
            write_json(rejection, dict(episode_id=eid, reason="missing video", video=str(missing[0])))
            continue
        if not args.latents_only:
            df = pd.read_parquet(parquet)
            if len(df) != n:
                raise ValueError(f"Episode {eid}: parquet/metadata lengths differ")
            pose = np.stack(df["observation.state.cartesian_position"]).astype(float)
            gripper = np.asarray(df["observation.state.gripper_position"].tolist(), dtype=float).reshape(n, -1)
            if pose.shape != (n, 6) or gripper.shape != (n, 1):
                raise ValueError(f"Episode {eid}: expected observed pose6 + gripper1")
            state = np.concatenate([pose, gripper], axis=1)
            if not np.isfinite(state).all():
                raise ValueError(f"Episode {eid}: nonfinite states")
        torch.manual_seed(args.seed + eid)
        invalid = False
        for video, target in zip(videos, latent_paths):
            if have_latents:
                continue
            try:
                frames = decode_video(mediapy.read_video, video, n)
            except InvalidVideo as error:
                write_json(rejection, dict(episode_id=eid, split=split, video=str(video),
                           expected_frames=n, reason=str(error), excluded_entire_episode=True))
                print(f"rank={rank} rejected_episode={eid} reason={error}", flush=True)
                invalid = True
                break
            # Official preprocessing: stride3, bilinear192x320, [-1,1], posterior sample.
            x = torch.from_numpy(frames[::3].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
            x = torch.nn.functional.interpolate(x, size=(192, 320), mode="bilinear", align_corners=False)
            latents = []
            with torch.inference_mode():
                for batch in x.split(args.encode_batch_size):
                    latents.append((vae.encode(batch.to(device)).latent_dist.sample() * vae.config.scaling_factor).cpu())
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".pt.tmp")
            torch.save(torch.cat(latents), temporary)
            temporary.replace(target)
        if invalid:
            continue
        if args.latents_only:
            print(f"rank={rank} episode={eid} split={split} frames={(n + 2) // 3} latents_only=true", flush=True)
            continue
        # Annotation is written last, marking this episode complete. Raw state
        # arrays remain at 15 Hz: Dataset_mix indexes them with rgb_id * 3.
        annotation = dict(episode_id=eid, texts=episode.get("tasks", episode.get("prompts", [])),
                          success=int(df["is_episode_successful"].iloc[0]),
                          video_length=len(state[::3]), state_length=len(state[::3]), raw_length=n,
                          states=state[::3].tolist(),
                          latent_videos=[{"latent_video_path": str(p.relative_to(root))} for p in latent_paths])
        for name in df.columns:
            if name.startswith(("observation.state.", "action.")):
                annotation[name] = [np.asarray(value).tolist() for value in df[name]]
        write_json(ann, annotation)
        print(f"rank={rank} episode={eid} split={split} frames={len(state[::3])}", flush=True)
    write_json(args.cache / "extraction_status" / f"rank_{rank:03d}.json",
               dict(rank=rank, world_size=world, assigned_episodes=len(episodes[rank::world]),
                    complete=True, latents_only=args.latents_only))


def finalize(args, episodes, provenance):
    # Deterministic metadata, no dependence on asynchronous directory listing.
    samples = {"train": [], "val": []}
    rejected = []
    for episode in episodes:
        eid = int(episode["episode_index"])
        rejection = args.cache / "rejected_episodes" / f"{eid}.json"
        if rejection.is_file():
            rejected.append(read_json(rejection))
            continue
        split = episode["split"]
        ann = read_json(args.cache / "droid/annotation" / split / f"{eid}.json")
        for video in ann["latent_videos"]:
            if not (args.cache / "droid" / video["latent_video_path"]).is_file():
                raise FileNotFoundError(video["latent_video_path"])
        # Train needs up to 10 prefix chunks; full 14-chunk inference needs57
        # frames (5 +13*4). Never pad missing GT at the end of a trajectory.
        frames = 41 if split == "train" else 57
        samples[split].extend(dict(episode_id=str(eid), frame_ids=[start + 6])
                              for start in range(max(0, ann["video_length"] - frames + 1)))
    if not all(samples.values()):
        raise ValueError("No complete train/val windows; smoke needs long episodes from both splits")
    for split, rows in samples.items():
        random.Random(args.seed).shuffle(rows)
        write_json(args.cache / "dataset_meta_info/droid" / f"{split}_sample.json", rows)
    stat = read_json(args.stat)
    stat = stat.get("dreamtamer", stat)
    if len(stat["state_01"]) != 7 or len(stat["state_99"]) != 7:
        raise ValueError("Expected checkpoint-compatible 7D action normalization")
    write_json(args.cache / "dataset_meta_info/droid/stat.json", stat)
    write_json(args.cache / "rejected_episodes_summary.json", rejected)
    write_json(args.cache / "PREPROCESS_READY", dict(provenance=provenance,
               episodes=len(episodes) - len(rejected), rejected_episodes=len(rejected),
               windows={s: len(v) for s, v in samples.items()},
               scope="smoke" if args.episode_ids else "full"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inspect", "extract", "finalize", "check"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--svd", type=Path)
    parser.add_argument("--stat", type=Path, default=Path(__file__).resolve().parents[2] / "splits/droid_official_action_stat.json", help="Normalization used by the base checkpoint; not re-fitted on val")
    parser.add_argument("--parquet-root", type=Path, help="Original LeRobot parquet root for prepared deliveries")
    parser.add_argument("--download-parquet", action="store_true", help="Fetch missing parquet only, at the delivery's pinned HF revision")
    parser.add_argument("--latents-only", action="store_true", help="Encode videos without parquet; no annotations or training-ready marker")
    parser.add_argument("--episode-ids", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encode-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.latents_only and args.mode != "extract":
        parser.error("--latents-only is only valid for extract; cannot finalize a latent-only cache")
    if args.parquet_root is None and args.cache:
        args.parquet_root = args.cache / "source_parquet"
    info, episodes = source(args.raw)
    if args.episode_ids:
        wanted = set(args.episode_ids)
        episodes = [e for e in episodes if e["episode_index"] in wanted]
        if len(episodes) != len(wanted):
            raise ValueError("Requested episode IDs absent from source")
    if args.mode == "inspect":
        for episode in (episodes[0], episodes[-1]):
            if info.get("contract") == "droid_public_history_v1":
                data = args.raw / "prepared" / episode["trajectory"]
                videos = [args.raw / episode["videos"][view] for view in ("ext1", "ext2", "wrist")]
            else:
                data, videos = paths(args.raw, info, episode["episode_index"])
            for path in [data, *videos]:
                print(f"{path}: {path.stat().st_size} bytes")
        print(json.dumps(dict(info=info, episodes=len(episodes), val_episodes=sum(e["split"] == "val" for e in episodes))))
        return
    if not all((args.cache, args.svd, args.stat)):
        parser.error("--cache, --svd and --stat are required")
    provenance = signature(args)
    marker = args.cache / "source.json"
    if args.mode == "extract":
        args.cache.mkdir(parents=True, exist_ok=True)
        with (args.cache / ".source.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                if (args.cache / "PREPROCESS_READY").exists() or (args.cache / "droid").exists():
                    raise ValueError("Refusing to relabel an existing unverified/RLDS cache")
                write_json(marker, provenance)
    if read_json(marker) != provenance:
        raise ValueError("Cache source/settings changed; use a different cache directory")
    if args.mode == "extract":
        extract(args, info, episodes)
    elif args.mode == "finalize":
        finalize(args, episodes, provenance)
    else:
        ready = read_json(args.cache / "PREPROCESS_READY")
        if ready["provenance"] != provenance or ready["scope"] != "full":
            raise ValueError("Production requires a matching full LeRobot cache, not a smoke/RLDS cache")
        print(json.dumps(ready))


if __name__ == "__main__":
    main()

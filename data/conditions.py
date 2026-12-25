"""Indexed native data. GT is kept out of the policy inputs."""
import copy
import hashlib
import json
import re
import random
import numpy as np
from pathlib import Path

import torch
from runner.native import VENDOR


def native_window(window, kind):
    """Translate a published source window into the backend's condition key."""
    start, count, stride = (window[k] for k in ("start_frame", "clip_nframes", "frame_stride"))
    expected = {"genie": (29, 1), "dreamdojo": (13, 4), "ctrlworld": (57, 3)}
    if (window["split"] != "eval" or start < 0 or (count, stride) != expected[kind]
            or window["stop_frame"] != start + (count - 1) * stride + 1):
        raise ValueError("Invalid evaluation window bounds or split")
    if kind == "ctrlworld":
        measured = window["measured_frame_indices"]
        if len(measured) != count or measured != sorted(set(measured)) or measured[0] < 0:
            raise ValueError("Expected one ordered measured action frame per DROID video frame")
        segment, anchor = window["segment_id"], window["anchor_frame"]
        episode, lo, hi = map(int, re.fullmatch(r"(\d+)_frames(\d+)_(\d+)", segment).groups())
        if (episode != window["episode_id"] or start != 3 * (lo + anchor - 6)
                or start < lo * 3 or window["stop_frame"] > hi * 3
                or window["sample_id"] != f"droid_{segment}_anchor_{anchor}"):
            raise ValueError("DROID source coordinates differ from segment coordinates")
        return dict(dataset_index=window["dataset_index"], episode_id=segment, frame_ids=[anchor])
    sample = window["sample_id"]
    task, episode, frame = map(int, re.fullmatch(r"task_(\d+)_episode_(\d+)_start_(\d+)", sample).groups())
    if (task, episode, frame) != (window["task_id"], window["episode_id"], start):
        raise ValueError("AgiBot source coordinates differ from sample ID")
    if kind == "dreamdojo" and (window["long_clip_nframes"], window["long_stop_frame"]) != (49, start + 193):
        raise ValueError("Invalid DreamDojo long evaluation window")
    return dict(condition_id=sample)


def read_index(path, kind):
    rows, ids, samples = [], set(), set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        if "sample_id" in source:
            row = native_window(source, kind)
        else:
            row = source
            if kind == "ctrlworld":
                if not {"dataset_index", "episode_id", "frame_ids"} <= row.keys() or int(row["dataset_index"]) < 0 or not row["frame_ids"]:
                    raise ValueError("Expected DROID dataset_index, episode_id and frame_ids")
            else:
                cid = row.get("condition_id")
                if not isinstance(cid, str) or not cid:
                    raise ValueError("Expected non-empty condition_id")
                if kind == "dreamdojo" and not re.fullmatch(r"task_\d+_episode_\d+_start_\d+", cid):
                    raise ValueError("DreamDojo requires task_<id>_episode_<id>_start_<frame> condition_id")
        if kind == "ctrlworld":
            key = row["dataset_index"]
            sample = (row["episode_id"], tuple(row["frame_ids"]))
        else:
            sample = key = row["condition_id"]
        if key in ids or sample in samples:
            raise ValueError(f"Repeated case in index: {key}")
        ids.add(key)
        samples.add(sample)
        rows.append(dict(row, window=source) if "sample_id" in source else row)
    if not rows:
        raise ValueError("Empty index")
    return rows


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validation_context(config):
    from runner.rl.trainer import validation_key
    validation = dict(config["validation"], manifest=file_hash(config["validation"]["manifest"]))
    return validation_key(validation, config["reward"])


class IndexedConditions(torch.utils.data.Dataset):
    def __init__(self, spec, backend, split, chunks):
        self.root = Path(spec["root"])
        self.rows = spec["cases"]
        self.backend, self.split, self.chunks = backend, split, chunks
        self.reader = self.make_reader(backend, split, chunks)

    def __len__(self):
        return len(self.rows)


class GenieConditions(IndexedConditions):
    def make_reader(self, backend, split, chunks):
        from data.genie_condition import PrepConditionDataset
        return PrepConditionDataset(dict(prep_root=str(self.root/"prep"),
            camera_order=["head","hand_left","hand_right"], history_indices=list(range(4)),
            samples=[dict(index=i, condition_id=r["condition_id"],relative_path=r["condition_id"])
                     for i,r in enumerate(self.rows)]), load_images=False)

    def __getitem__(self, i):
        row, backend = self.rows[i], self.backend

        from runner.rewards.video_metrics import read_rgb_video
        cid = row["condition_id"]
        root = self.root/"selected_samples"/"samples"/cid
        gt = {c:np.stack(read_rgb_video(root/f"{c}_29_frames.mp4",max_frames=29))
              for c in ("head","hand_left","hand_right")}
        if any(len(v)!=29 for v in gt.values()):
            raise ValueError(f"Truncated GT: {cid}")
        return dict(condition_id=cid, native=backend.runtime.prepare_condition(self.reader[i]),gt=gt)


class DreamDojoConditions(IndexedConditions):
    def make_reader(self, backend, split, chunks):
        from data.agibot_dreamdojo import AgiBotConditions
        return AgiBotConditions(self.root, self.root, VENDOR/"DreamDojo")

    def __getitem__(self, i):
        row, backend = self.rows[i], self.backend

        cid = row["condition_id"]
        data = self.reader.load(cid, chunks=self.chunks)
        gt = data["gt"] if self.split=="eval" else data["gt"][-13:]
        return dict(condition_id=cid, native=data, gt={"head":gt})


class DroidConditions(IndexedConditions):
    def make_reader(self, backend, split, chunks):
        from data.droid_reader import DroidWindows
        args = copy.copy(backend.args)
        args.dataset_root_path, args.dataset_meta_info_path = str(self.root), str(self.root/"dataset_meta_info")
        args.num_frames = max(args.pred_step, args.pred_step + (chunks-1)*(args.pred_step-1) - args.num_history)
        if split=="train":
            args.num_frames = 35
        return DroidWindows(args, mode="val" if split=="eval" else "train",
                            samples=self.rows if split == "eval" else None)


    def __getitem__(self, i):
        row, backend = self.rows[i], self.backend
        idx = row["dataset_index"]
        lookup = i if self.split == "eval" else idx
        actual = self.reader.samples[lookup]
        if any(actual[k] != row[k] for k in ("episode_id","frame_ids")):
            raise ValueError(f"DROID metadata no longer matches index {idx}")
        # All branch ranks must use identical native windows, even after only
        # rank zero ran SAM3 or a metric that consumed process-global RNG.
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            seed = getattr(self, "window_seed", 0) + idx
            random.seed(seed)
            np.random.seed(seed % 2**32)
            sample = self.reader[lookup]
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        first = sample["latent"][0:1].to(next(backend.model.unet.parameters()).device)
        steps, history = backend.args.pred_step, backend.args.num_history
        sample_action = sample["action"][None]
        frames = [first] * (4*history)
        actions = [sample_action[:,0].to(first)] * (4*history)
        count = getattr(self, "prefix_count", 0)
        for n in range(count+1):
            start = n*(steps-1)
            cmd = sample_action[:, start:start+steps].to(first)
            native = dict(current_latent=frames[-1],
                history_latents=torch.stack([frames[j] for j in backend.args.history_idx],1),
                action=torch.cat([torch.stack([actions[j] for j in backend.args.history_idx],1),cmd],1),
                text=[sample["text"]], future_shape=(1,steps,*first.shape[1:]))
            if n<count:
                from models.ctrl_world.pipeline_ctrl_world import CtrlWorldDiffusionPipeline
                args = backend.args
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    token=backend.model.action_encoder(native["action"])
                    _, prediction=CtrlWorldDiffusionPipeline.__call__(backend.model.pipeline,
                        image=frames[-1], text=token, width=args.width,height=3*args.height,
                        num_frames=steps, history=native["history_latents"],num_inference_steps=50,
                        decode_chunk_size=args.decode_chunk_size,min_guidance_scale=1.,max_guidance_scale=1.,
                        fps=args.fps,motion_bucket_id=args.motion_bucket_id,output_type="latent",return_dict=False,
                        frame_level_cond=args.frame_level_cond,his_cond_zero=args.his_cond_zero,
                        generator=torch.Generator(device=first.device).manual_seed(seed+n))
                frames.append(prediction[:,-1])
                actions.append(cmd[:,-1])
        gt = backend._decode(sample["latent"][None,start:start+steps].to(first)) if self.split=="train" or getattr(self, "decode_gt", False) else {}
        return dict(condition_id=str(idx), native=native, sample=sample, gt=gt)


DATASETS = {"agibot_genie": ("genie", GenieConditions),
            "agibot_dreamdojo": ("dreamdojo", DreamDojoConditions),
            "droid": ("ctrlworld", DroidConditions)}

def build_dataset(config, backend, kind, *, split="train", chunks=1):
    model, reader = DATASETS[config["name"]]
    spec = json.loads(Path(config["manifest"]).read_text())
    if model != kind or spec["backend"] != kind or spec["split"] != split:
        raise ValueError(f"Dataset {config['name']} and its manifest must match {kind}/{split}")
    return reader(spec, backend, split, chunks)

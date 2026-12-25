"""Native DreamDojo inputs for AgiBot and converted GR1 trajectories."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from data.agibot import agibot_ids, shard_records


GR1_VIDEO_PATTERN = re.compile(
    r"^(?:videos/)?(?P<source>[^/]+)/episode_(?P<episode>\d+)_start_(?P<start>\d+)\.mp4$"
)


ACTION_COLUMNS = [f"actions.{name}.position" for name in ("joint", "effector", "head", "waist")] + ["actions.robot.velocity"]
STATE_COLUMNS = [f"observation.states.{name}.position" for name in ("joint", "effector", "head", "waist")]


def official_frame_indices(start, episode_length, chunks=1):
    """Extra baseline, then ``12 * chunks + 1`` frames at stride four.

    DreamDojo's autoregressive CLI feeds the last frame of one 12-action
    chunk back as the first frame of the next chunk.  Keeping the complete
    native sequence here lets the trainer slice it without re-packing state
    or accidentally using future GT frames as conditioning.
    """
    if start < 0 or start >= episode_length:
        raise ValueError("Condition start outside episode")
    if chunks < 1:
        raise ValueError("chunks must be positive")
    return np.clip(start + 4*np.arange(-1, 12 * chunks + 1), 0, episode_length-1)


def read_native_frames(path, offset_seconds, indices):
    """Seek the short raw-video window; never decode the whole shard."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.base_rate or stream.guessed_rate or stream.average_rate)
        first_time = offset_seconds + int(indices[0])/fps
        container.seek(int(max(0, first_time-1)/float(stream.time_base)), stream=stream, backward=True)
        wanted = set(map(int, indices))
        found = {}
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            index = round((frame.time-offset_seconds)*fps)
            if index in wanted:
                found[index] = frame.to_ndarray(format="rgb24")
            if index >= indices[-1]:
                break
        if wanted != found.keys():
            raise ValueError(f"Missing requested video frames in {path}: {wanted-found.keys()}")
    return np.stack([found[int(i)] for i in indices]), fps/4


def minmax(values, stats):
    values = np.asarray(values, dtype=np.float32)
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    if values.shape[-1] != len(low) or not np.isfinite(values).all():
        raise ValueError("Invalid AgiBot action/state shape or non-finite values")
    span = high - low
    return np.where(span > 0, 2 * (values - low) / np.where(span > 0, span, 1) - 1, 0).astype(np.float32)


def pack_actions(raw_actions, raw_state, stats):
    """Match upstream dataset.py: baseline + blocks of four, slots 147:169.

    raw_actions[0] is the extra PRE-condition baseline. Rows 1: are the
    commanded actions at the condition frame through the penultimate frame.
    Also preserve upstream's state write-through into action_seq[0, :20].
    """
    normalized = minmax(raw_actions, stats["action"])
    count = len(normalized) - 1
    if count <= 0 or count % 4 or normalized.shape[1] != 22:
        raise ValueError("Expected 1+4k rows of 22D AgiBot actions")
    deltas = np.concatenate([normalized[t:t+4] - normalized[t-1] for t in range(1, count+1, 4)])
    packed = np.zeros((count, 384), dtype=np.float32)
    packed[:, 147:169] = deltas
    state = minmax(raw_state, stats["observation.state"]).reshape(-1)
    if len(state) != 20:
        raise ValueError("Expected official AgiBot 20D observation state")
    packed[0, :20] = state
    return packed


class AgiBotConditions:
    def __init__(self, conditions_root, raw_root, dreamdojo_root):
        self.root, self.raw_root = Path(conditions_root), Path(raw_root)
        self.stats = json.loads((Path(dreamdojo_root) / "shared_meta/AgiBot_stats.json").read_text())
        self.by_raw_id = shard_records(self.raw_root)
        self.records = {(r["repo"], int(r["episode_index"])): r for r in self.by_raw_id.values()}

    def resolve_source(self, condition_id):
        task, ep, start = map(int, re.fullmatch(r"task_(\d+)_episode_(\d+)_start_(\d+)", condition_id).groups())
        record = self.by_raw_id.get((task, ep))
        if record is not None:
            return dict(task_id=task, raw_episode_id=ep, start=start,
                        source_repo=record["repo"], episode_index=record["episode_index"])
        return dict(task_id=task, raw_episode_id=ep, start=start, source_repo=f"raw_agibotworld_task_{task}")

    def ids(self, split):
        return agibot_ids(self.root, split, "dreamdojo")

    @lru_cache(maxsize=4)
    def episode(self, repo, episode_index):
        import pyarrow.dataset as ds
        files = sorted((self.raw_root / repo / "data").glob("*/*.parquet"))
        if not files:
            raise FileNotFoundError(repo)
        columns = ["frame_index", "timestamp", *ACTION_COLUMNS, *STATE_COLUMNS]
        table = ds.dataset(files, format="parquet").to_table(
            columns=columns, filter=ds.field("episode_index") == episode_index)
        table = table.sort_by("frame_index")
        return {name: np.asarray(table[name].to_pylist()) for name in columns}

    @lru_cache(maxsize=4)
    def raw_episode(self, task_id, raw_episode_id):
        """Read later AgiWorld task drops from their native HDF5 layout."""
        import h5py

        path = self.raw_root / "proprio_stats" / str(task_id) / str(raw_episode_id) / "proprio_stats.h5"
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as handle:
            arrays = {
                "frame_index": np.arange(len(handle["timestamp"]), dtype=np.int64),
                "actions.joint.position": np.asarray(handle["action/joint/position"]),
                "actions.effector.position": np.asarray(handle["action/effector/position"]),
                "actions.head.position": np.asarray(handle["action/head/position"]),
                "actions.waist.position": np.asarray(handle["action/waist/position"]),
                "actions.robot.velocity": np.asarray(handle["action/robot/velocity"]),
                "observation.states.joint.position": np.asarray(handle["state/joint/position"]),
                "observation.states.effector.position": np.asarray(handle["state/effector/position"]),
                "observation.states.head.position": np.asarray(handle["state/head/position"]),
                "observation.states.waist.position": np.asarray(handle["state/waist/position"]),
            }
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1 or not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError(f"Invalid raw AgiWorld episode task={task_id} episode={raw_episode_id}")
        return arrays

    def load(self, condition_id, chunks=1, offset=0):
        if offset != 0:
            raise ValueError("AgiBot native conditions do not support an inner clip offset")
        import torch
        prep = self.root / "prep" / condition_id
        if (prep / "source.json").exists():
            source = json.loads((prep / "source.json").read_text())
        else:
            source = self.resolve_source(condition_id)
        start, length = int(source["start"]), 12 * int(chunks) + 1
        raw_source = source["source_repo"].startswith("raw_agibotworld_task_")
        episode = (
            self.raw_episode(int(source["task_id"]), int(source["raw_episode_id"]))
            if raw_source else
            self.episode(source["source_repo"], int(source["episode_index"]))
        )
        # Same first/last boundary padding as upstream retrieve_data_and_pad.
        # Two existing Genie windows start at zero; do not silently drop them.
        required = official_frame_indices(start, len(episode["frame_index"]), chunks=chunks)
        positions = np.searchsorted(episode["frame_index"], required)
        if positions[-1] >= len(episode["frame_index"]) or not np.array_equal(episode["frame_index"][positions], required):
            raise ValueError(f"{condition_id}: missing/non-contiguous action timestamps")
        # Upstream drops the baseline image, and the final action is unused.
        raw_actions = np.concatenate([episode[c][positions[:-1]] for c in ACTION_COLUMNS], axis=1)
        raw_state = np.concatenate([episode[c][positions[0]] for c in STATE_COLUMNS])
        actions = pack_actions(raw_actions, raw_state, self.stats)
        if raw_source:
            gt_path = (self.raw_root / "observations" / str(source["task_id"])
                       / str(source["raw_episode_id"]) / "videos/head_color.mp4")
            if not gt_path.is_file():
                gt_path = self.raw_root / "observations_rgb" / str(source["task_id"]) / str(source["raw_episode_id"]) / "videos/head_color.mp4"
            offset_seconds = 0.0
        else:
            record = self.records[(source["source_repo"], int(source["episode_index"]))]
            camera = record["cameras"]["head"]
            gt_path = self.raw_root / camera["video_path"]
            offset_seconds = float(camera["from_timestamp"])
        try:
            frames, fps = read_native_frames(gt_path, offset_seconds, required[1:])
        except Exception as exc:
            raise RuntimeError(f"Video load failed: condition={condition_id}, path={gt_path}, "
                               f"offset={offset_seconds}, frames={required[1:].tolist()}") from exc
        if len(frames) != length or frames.shape[1:3] != (480, 640):
            raise ValueError(f"Unexpected GT shape {frames.shape}; no silent resampling")
        # No GT future frame enters the policy conditioning batch.
        condition_video = np.zeros_like(frames)
        condition_video[0] = frames[0]
        return dict(condition_id=condition_id, source=source, prep_dir=str(prep), fps=fps,
                    gt=frames, video=torch.from_numpy(condition_video).permute(3, 0, 1, 2),
                    action=torch.from_numpy(actions), action_baseline_frame=int(required[0]),
                    action_baseline_padded=start < 4,
                    chunks=int(chunks), action_frames=required[1:-1].tolist(), video_frames=required[1:].tolist(),
                    temporal_protocol="official_agibot_13f_stride4", gt_path=str(gt_path))


def chunk_view(data, index):
    """Return one official 12-action chunk from a multi-chunk sample.

    ``video`` is a zero-filled conditioning clip with only its first frame
    populated.  The caller may replace that first frame with the previous
    generated chunk's final frame; all later frames remain zero so GT never
    leaks into the policy input.
    """
    total = int(data.get("chunks", 1))
    if not 0 <= index < total:
        raise IndexError(index)
    lo, hi = 12 * index, 12 * (index + 1)
    import torch
    gt = data["gt"][lo:hi + 1]
    video = torch.zeros_like(data["video"][:, lo:hi + 1])
    video[:, 0] = torch.from_numpy(gt[0]).permute(2, 0, 1)
    return dict(data, gt=gt, video=video, action=data["action"][lo:hi],
                chunks=1, chunk_index=index,
                action_frames=data["action_frames"][lo:hi],
                video_frames=data["video_frames"][lo:hi + 1])

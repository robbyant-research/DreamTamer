from __future__ import annotations
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence
import json
import numpy as np
SPLITS = Path(__file__).resolve().parents[1] / "splits"


def agibot_ids(root, split, backend):
    """Use local lists when present and reproduce the released DreamDojo exclusion."""
    local = root / f"{split}_ids.txt"
    released = SPLITS / local.name
    ids = (local if local.is_file() else released).read_text().split()
    if backend == "dreamdojo" and split == "train" and ids == released.read_text().split():
        ids = [cid for cid in ids if not cid.startswith("task_360_episode_672797_")]
    return ids


CAMERAS = ("head","hand_left","hand_right")
WINDOW_LENGTH, HISTORY_FRAMES = 29, 4
ALPHA_UNSCALED_CALIBRATION_SIZES = {"head": (1280,720), "hand_left": (848,480), "hand_right": (848,480)}
@dataclass(frozen=True)
class WindowSelection:
    condition_id: str
    task_id: int
    episode_index: int
    raw_episode_id: int
    start: int
    length: int
    arm_motion_score: float
    gripper_interaction_score: float = 0.0
    selection_category: str = "motion"
    split: str = ""
    event_arm: int = -1
    event_offset: int = -1
    event_delta: float = 0.0
    post_event_motion: float = 0.0
    event_skill: str = ""
    event_action_text: str = ""


def _write_video(path: Path, frames: Sequence[np.ndarray], fps: int = 30) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    output = av.open(str(path), mode="w")
    stream = output.add_stream("libx264", rate=fps)
    stream.width = int(frames[0].shape[1])
    stream.height = int(frames[0].shape[0])
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "fast"}
    for array in frames:
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in stream.encode(frame):
            output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
    output.close()


def _write_condition(
    reader: RawTaskWindowReader,
    record: dict[str, Any],
    selection: WindowSelection,
    output_root: Path,
    *,
    resume: bool = False,
    audit_before_frames: int = 0,
    audit_after_frames: int = 0,
) -> str:
    from PIL import Image

    prep_dir = output_root / "prep" / selection.condition_id
    gt_dir = output_root / "selected_samples" / "samples" / selection.condition_id
    write_context = audit_before_frames > 0 or audit_after_frames > 0
    if _condition_complete(prep_dir, gt_dir, require_context=write_context):
        if resume:
            return "skipped"
        raise FileExistsError(
            f"refusing to overwrite existing condition {selection.condition_id}"
        )
    if (prep_dir.exists() or gt_dir.exists()) and not resume:
        raise FileExistsError(
            f"refusing to overwrite incomplete condition {selection.condition_id}"
        )
    prep_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    positions, orientations, effectors, _ = reader.states(record)
    window = slice(selection.start, selection.start + selection.length)
    actions = np.concatenate(
        [
            positions[window, 0],
            orientations[window, 0],
            effectors[window, 0, None],
            positions[window, 1],
            orientations[window, 1],
            effectors[window, 1, None],
        ],
        axis=1,
    ).astype(np.float32)
    if actions.shape != (WINDOW_LENGTH, 16) or not np.isfinite(actions).all():
        raise ValueError(f"invalid generated action array: {actions.shape}")
    np.save(prep_dir / "actions.npy", actions)

    event_frame = selection.start + (
        selection.event_offset if selection.event_offset >= 0 else HISTORY_FRAMES
    )
    context_start = max(0, event_frame - audit_before_frames)
    context_stop = min(int(record["length"]), event_frame + audit_after_frames)
    context_length = context_stop - context_start

    for camera in CAMERAS:
        intrinsic, extrinsics = reader.camera_arrays(
            record, camera, selection.start, selection.length
        )
        np.save(prep_dir / f"intrinsic_{camera}.npy", intrinsic)
        np.save(prep_dir / f"extrinsic_{camera}.npy", extrinsics)
        frames = reader.video_frames(
            record, camera, selection.start, selection.length
        )
        history_dir = prep_dir / f"{camera}_color"
        history_dir.mkdir(exist_ok=True)
        for frame_index, frame in enumerate(frames[:HISTORY_FRAMES]):
            Image.fromarray(frame).save(history_dir / f"{frame_index}.png")
        _write_video(gt_dir / f"{camera}_29_frames.mp4", frames)
        if write_context:
            context_frames = reader.video_frames(
                record, camera, context_start, context_length
            )
            _write_video(gt_dir / f"{camera}_context.mp4", context_frames)

    metadata = {
        **asdict(selection),
        "source_repo": record["repo"],
        "task_text": record.get("tasks", []),
        "context_start": context_start if write_context else None,
        "context_length": context_length if write_context else 0,
    }
    (prep_dir / "source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (gt_dir / "source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return "written"


def _condition_complete(
    prep_dir: Path, gt_dir: Path, *, require_context: bool = False
) -> bool:
    required = [
        prep_dir / "actions.npy",
        prep_dir / "source.json",
        gt_dir / "source.json",
    ]
    for camera in CAMERAS:
        required.extend(
            [
                prep_dir / f"intrinsic_{camera}.npy",
                prep_dir / f"extrinsic_{camera}.npy",
                gt_dir / f"{camera}_29_frames.mp4",
                *(prep_dir / f"{camera}_color" / f"{index}.png" for index in range(4)),
            ]
        )
        if require_context:
            required.append(gt_dir / f"{camera}_context.mp4")
    return all(path.is_file() and path.stat().st_size > 0 for path in required)
def scale_alpha_intrinsic_for_video(
    camera: str,
    intrinsic: np.ndarray,
    *,
    head_intrinsic: np.ndarray,
    video_size: tuple[int, int],
    head_video_size: tuple[int, int],
) -> np.ndarray:
    """Scale the known Alpha raw-calibration mode to materialized RGB size."""

    head_width, head_height = head_video_size
    head_principal_point_outside = not (
        0.0 <= float(head_intrinsic[0, 2]) < head_width
        and 0.0 <= float(head_intrinsic[1, 2]) < head_height
    )
    if not head_principal_point_outside:
        return intrinsic.copy()

    source_width, source_height = ALPHA_UNSCALED_CALIBRATION_SIZES[camera]
    target_width, target_height = video_size
    scale = np.diag(
        [target_width / source_width, target_height / source_height, 1.0]
    ).astype(np.float32)
    return scale @ intrinsic


class RawTaskWindowReader:
    """Reader for native per-episode HDF5 or manifest-indexed Parquet/video shards."""

    def __init__(self, dataset_root: str | Path):
        self.root = Path(dataset_root).expanduser().resolve()

    def states(
        self, record: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if "data" in record:
            import pyarrow.parquet as pq
            columns = ["observation.states.end.position", "observation.states.end.orientation",
                       "observation.states.effector.position", "actions.effector.position"]
            data = record["data"]
            table = pq.read_table(self.root / data["parquet_path"], columns=columns, memory_map=True)
            rows = table.slice(data["row_start"], record["length"])
            positions, orientations, effectors, effector_actions = (
                np.asarray(rows[c].to_pylist(), dtype=np.float32) for c in columns)
        else:
            import h5py

            with h5py.File(self.root / record["proprio_path"], "r") as handle:
                positions = np.asarray(handle["state/end/position"], dtype=np.float32)
                orientations = np.asarray(
                    handle["state/end/orientation"], dtype=np.float32
                )
                effectors = np.asarray(
                    handle["state/effector/position"], dtype=np.float32
                )
                effector_actions = np.asarray(
                    handle["action/effector/position"], dtype=np.float32
                )
        length = int(record["length"])
        arrays = (positions, orientations, effectors, effector_actions)
        expected = ((length, 2, 3), (length, 2, 4), (length, 2), (length, 2))
        for name, value, shape in zip(
            ("end position", "end orientation", "effector", "effector action"),
            arrays,
            expected,
        ):
            if value.shape != shape:
                raise ValueError(
                    f"task={record['task_id']} episode={record['raw_episode_id']} "
                    f"unexpected {name} shape {value.shape}, expected {shape}"
                )
            if not np.isfinite(value).all():
                raise ValueError(
                    f"task={record['task_id']} episode={record['raw_episode_id']} "
                    f"contains non-finite {name}"
                )
        return arrays

    @staticmethod
    @lru_cache(maxsize=256)
    def _json(path: str) -> Any:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    @lru_cache(maxsize=256)
    def _video_size(path: str) -> tuple[int, int]:
        import av

        with av.open(path) as container:
            stream = container.streams.video[0]
            return int(stream.codec_context.width), int(stream.codec_context.height)

    def camera_arrays(
        self, record: dict[str, Any], camera: str, start: int, length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        calibration = record["calibration"][camera]
        intrinsic_data = self._json(
            str(self.root / calibration["intrinsic_path"])
        )["intrinsic"]
        intrinsic = np.asarray(
            [
                [intrinsic_data["fx"], 0.0, intrinsic_data["ppx"]],
                [0.0, intrinsic_data["fy"], intrinsic_data["ppy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        if "data" not in record:
            head_calibration = record["calibration"]["head"]
            head_data = self._json(
                str(self.root / head_calibration["intrinsic_path"])
            )["intrinsic"]
            head_intrinsic = np.asarray(
                [
                    [head_data["fx"], 0.0, head_data["ppx"]],
                    [0.0, head_data["fy"], head_data["ppy"]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            intrinsic = scale_alpha_intrinsic_for_video(
                camera,
                intrinsic,
                head_intrinsic=head_intrinsic,
                video_size=self._video_size(
                    str(self.root / record["cameras"][camera]["video_path"])
                ),
                head_video_size=self._video_size(
                    str(self.root / record["cameras"]["head"]["video_path"])
                ),
            )
        rows = self._json(str(self.root / calibration["extrinsic_path"]))[
            start : start + length
        ]
        extrinsics = []
        for row in rows:
            value = row["extrinsic"]
            matrix = np.eye(4, dtype=np.float32)
            matrix[:3, :3] = np.asarray(value["rotation_matrix"], dtype=np.float32)
            matrix[:3, 3] = np.asarray(
                value["translation_vector"], dtype=np.float32
            )
            extrinsics.append(matrix)
        result = np.stack(extrinsics)
        if result.shape != (length, 4, 4):
            raise ValueError(
                f"task={record['task_id']} episode={record['raw_episode_id']} "
                f"unexpected {camera} extrinsic shape {result.shape}"
            )
        return intrinsic, result

    def video_frames(
        self, record: dict[str, Any], camera: str, start: int, length: int
    ) -> list[np.ndarray]:
        import av

        path = self.root / record["cameras"][camera]["video_path"]
        container = av.open(str(path))
        stream = container.streams.video[0]
        rate = stream.base_rate or stream.guessed_rate or stream.average_rate
        fps = float(rate)
        if fps <= 0:
            container.close()
            raise RuntimeError(f"invalid FPS in {path}")
        target_time = float(record["cameras"][camera].get("from_timestamp", 0)) + start / fps
        seek_time = max(0.0, target_time - 2.0)
        container.seek(
            int(seek_time / float(stream.time_base)), stream=stream, backward=True
        )
        frames = []
        for frame in container.decode(stream):
            if frame.time is None or frame.time + 1.0e-6 < target_time:
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == length:
                break
        container.close()
        if len(frames) != length:
            raise RuntimeError(
                f"short video window {path}: expected {length}, got {len(frames)}"
            )
        return frames


@lru_cache(maxsize=1)
def shard_records(root):
    candidate = root / "processed/manifest.jsonl"
    path = candidate if candidate.is_file() else SPLITS / "agibot_beta.jsonl"
    with path.open() as f:
        return {(int(r["task_id"]), int(r["raw_episode_id"])): r
                for r in (json.loads(line) for line in f if line.strip())}


def materialize_genie_window(raw_root, output_root, condition_id):
    """Write exactly the requested window, preserving the native calibration and GT codec."""
    import h5py
    import re
    task, episode, start = map(int, re.fullmatch(
        r"task_(\d+)_episode_(\d+)_start_(\d+)", condition_id).groups())
    record = shard_records(raw_root).get((task, episode))
    if record is not None:
        if start + WINDOW_LENGTH > record["length"]:
            raise ValueError(f"Incomplete 29-frame window: {condition_id}")
        selection = WindowSelection(condition_id, task, record["episode_index"], episode, start, WINDOW_LENGTH, 0.)
        return _write_condition(RawTaskWindowReader(raw_root), record, selection, output_root, resume=True)
    path = Path(str(task)) / str(episode)
    proprio = Path("proprio_stats") / path / "proprio_stats.h5"
    with h5py.File(raw_root / proprio) as handle:
        length = len(handle["state/end/position"])
    if start + WINDOW_LENGTH > length:
        raise ValueError(f"Incomplete 29-frame window: {condition_id}")
    observations = next((d for d in ("observations", "observations_rgb")
                         if (raw_root / d / path / "videos").is_dir()), None)
    if observations is None:
        raise FileNotFoundError(f"No videos for {condition_id}")
    record = dict(task_id=task, raw_episode_id=episode, length=length,
                  repo=f"raw_agibotworld_task_{task}", proprio_path=str(proprio),
                  calibration={}, cameras={})
    for camera in CAMERAS:
        record["cameras"][camera] = {"video_path": str(Path(observations)/path/"videos"/f"{camera}_color.mp4")}
        base = Path("parameters")/path/"camera"
        record["calibration"][camera] = dict(intrinsic_path=str(base/f"{camera}_intrinsic_params.json"),
            extrinsic_path=str(base/f"{camera}_extrinsic_params_aligned.json"))
    selection = WindowSelection(condition_id, task, episode, episode, start, WINDOW_LENGTH, 0.)
    return _write_condition(RawTaskWindowReader(raw_root), record, selection, output_root, resume=True)

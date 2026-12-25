"""Build a local data manifest from an index, not a copy of the dataset."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from data.conditions import DATASETS, read_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config_file", type=Path, help="Use the dataset from an RL experiment")
    selection.add_argument("--backend", choices=["dreamdojo", "ctrlworld", "genie"])
    p.add_argument("--index", type=Path, help="JSONL of condition IDs or DROID case keys")
    p.add_argument("--root", type=Path, required=True, help="Local AgiBot raw, Genie prepared or DROID cache root")
    p.add_argument("--split", choices=["train", "eval"], required=True)
    p.add_argument("--raw-genie", type=Path, help="Materialize the indexed Alpha or Beta windows into --root")
    p.add_argument("--allow-overlap", action="store_true",
                   help="Allow training indices that overlap the released evaluation episodes")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.config_file:
        config = yaml.safe_load(a.config_file.read_text())
        a.backend, _ = DATASETS[config["dataset"]["name"]]
        if a.backend != config["backend"]:
            p.error("The configured dataset does not match the policy")
    root = a.root.resolve()
    ready = root / "PREPROCESS_READY"
    public_droid = (
        a.backend == "ctrlworld"
        and ready.exists()
        and json.loads(ready.read_text()).get("provenance", {}).get("format") == "lerobot-v2"
    )
    released = Path(__file__).resolve().parent / "splits" / f"{a.backend}.jsonl"
    if a.index is None and a.split == "eval" and not public_droid:
        a.index = released

    explicit_index = a.index is not None
    if a.index is not None:
        rows = read_index(a.index, a.backend)
    elif a.backend == "ctrlworld":
        split = "val" if a.split == "eval" else "train"
        a.index = root / "dataset_meta_info/droid" / f"{split}_sample.json"
        rows = json.loads(a.index.read_text())
        for i, row in enumerate(rows):
            row["dataset_index"] = i
    else:
        from data.agibot import agibot_ids
        rows = [{"condition_id": cid} for cid in agibot_ids(root, "train", a.backend)]

    if not rows:
        raise ValueError("Empty selection")
    if public_droid and not explicit_index:
        # The official split is episode-based. The aligned paper panel uses different IDs.
        if any((int(r["episode_id"]) % 100 == 99) != (a.split == "eval") for r in rows):
            raise ValueError("Unexpected episode in Ctrl-World split")
    elif not public_droid and a.split == "train" and not a.allow_overlap:
        if any("window" in row for row in rows):
            raise ValueError("An evaluation manifest cannot be used for training")
        evaluation = read_index(released, a.backend)
        # No windows from an evaluation episode may enter training.
        def episode(row):
            return (str(row["episode_id"]).split("_frames")[0] if a.backend == "ctrlworld"
                    else row["condition_id"].split("_start_")[0])
        if {episode(r) for r in evaluation} & {episode(r) for r in rows}:
            raise ValueError("Training and released evaluation episodes overlap")
    if a.backend == "genie":
        from data.agibot import materialize_genie_window
        for r in rows:
            cid = r["condition_id"]
            if a.raw_genie:
                materialize_genie_window(a.raw_genie.resolve(), root, cid)
            for path in [root/"prep"/cid/"actions.npy", *(
                    root/"selected_samples"/"samples"/cid/f"{c}_29_frames.mp4"
                    for c in ("head", "hand_left", "hand_right"))]:
                if not path.is_file():
                    raise FileNotFoundError(path)
    elif a.backend == "ctrlworld" and not public_droid:
        meta = root/"dataset_meta_info"/"droid"/("val_sample.json" if a.split == "eval" else "train_sample.json")
        # Stable segment/anchor keys allow an independently reordered local validation table.
        lookup = None
        if a.split == "eval" and meta.exists():
            lookup = {(r["episode_id"], tuple(r["frame_ids"])) for r in json.loads(meta.read_text())}
        training_rows = json.loads(meta.read_text()) if a.split == "train" and explicit_index else None
        for row in rows:
            key = (row["episode_id"], tuple(row["frame_ids"]))
            if lookup is not None and key not in lookup:
                raise ValueError(f"DROID metadata/index mismatch: {key}")
            if training_rows is not None:
                actual = training_rows[row["dataset_index"]]
                if (actual["episode_id"], tuple(actual["frame_ids"])) != key:
                    raise ValueError(f"DROID training metadata/index mismatch: {key}")
            if a.split == "eval":
                ann = root / "droid/annotation/val" / (row["episode_id"] + ".json")
                if "window" in row:
                    label = json.loads(ann.read_text())
                    window = row["window"]
                    if (label["original_episode_id"] != window["episode_id"]
                            or label["source_episode_id"] != window["measured_episode_id"]
                            or label["latent_frame_offset"] * 3 + 3 * (row["frame_ids"][0] - 6) != window["start_frame"]):
                        raise ValueError(f"DROID source identity mismatch: {key}")
                elif not ann.is_file():
                    raise FileNotFoundError(ann)
    elif a.backend == "dreamdojo":
        from data.agibot_dreamdojo import AgiBotConditions
        from runner.native import VENDOR
        reader = AgiBotConditions(root, root, VENDOR/"DreamDojo")
        for row in rows:
            source = reader.resolve_source(row["condition_id"])
            if "window" in row:
                window = row["window"]
                if (source["source_repo"], source.get("episode_index")) != (window["source_reference"], window.get("source_episode_index")):
                    raise ValueError(f"AgiBot source identity mismatch: {row['condition_id']}")
            if "episode_index" in source:
                record = reader.records[(source["source_repo"], source["episode_index"])]
                paths = [root/record["data"]["parquet_path"], root/record["cameras"]["head"]["video_path"]]
            else:
                paths = [root/"proprio_stats"/str(source["task_id"])/str(source["raw_episode_id"])/"proprio_stats.h5"]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
    manifest = dict(
        backend=a.backend, split=a.split, root=str(root),
        index_sha256=hashlib.sha256(a.index.read_bytes() if a.index else json.dumps(rows).encode()).hexdigest(),
        cases=rows,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as f:
        json.dump(manifest, f, indent=None if public_droid else 2)
    print(f"Indexed {len(rows)} {a.backend} {a.split} cases.")


if __name__ == "__main__":
    main()

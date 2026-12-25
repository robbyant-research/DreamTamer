"""Content-keyed, atomic storage of warmed compact FDCE GT references."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


CACHE_VERSION = "dreamtamer_compact_gt_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extractor_identity(config):
    weights = {}
    for name in ("sam3_checkpoint", "cowtracker_checkpoint"):
        path = Path(config[name]).expanduser().resolve()
        stat = path.stat()
        weights[name] = (path.name, stat.st_size, stat.st_mtime_ns)
    return dict(version=CACHE_VERSION, weights=weights)


class GTReferenceCache:
    def __init__(self, directory, namespace, *, warmup=True):
        self.directory = Path(directory).expanduser()
        self.namespace = digest(namespace)
        self.warmed = not warmup
        self.stats = dict(hits=0, misses=0, warmups=0)

    def prepare(self, gt, settings, compute):
        gt = np.ascontiguousarray(gt)
        identity = dict(namespace=self.namespace, gt_sha256=hashlib.sha256(memoryview(gt)).hexdigest(),
                        shape=list(gt.shape), dtype=str(gt.dtype), **settings)
        key = digest(identity)
        path = self.directory / key[:2] / f"{key}.npz"
        started = time.perf_counter()
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as saved:
                    metadata = json.loads(str(saved["metadata"]))
                    if metadata.get("identity") == identity:
                        reference = metadata["reference"]
                        reference["anchors"] = saved["anchors"].copy()
                        reference["compact"] = dict(
                            reference_tracks=saved["reference_tracks"].copy(),
                            reference_visibility=saved["reference_visibility"].copy(),
                            spatial_shape=tuple(gt.shape[1:3]),
                        )
                        self.stats["hits"] += 1
                        return reference, dict(hit=True, key=key, read_seconds=time.perf_counter()-started)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        self.stats["misses"] += 1
        info = dict(hit=False, key=key, warmup_seconds=0.)
        if not self.warmed:
            compute()  # Discard lazy-initialization output before freezing the reference.
            self.warmed = True
            self.stats["warmups"] += 1
            info["warmup_seconds"] = time.perf_counter()-started
        started = time.perf_counter()
        reference = compute()
        info["compute_seconds"] = time.perf_counter()-started
        started = time.perf_counter()
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(identity=identity, reference={k: v for k, v in reference.items()
                                                    if k not in {"anchors", "compact"}})
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            np.savez_compressed(stream, metadata=json.dumps(metadata), anchors=reference["anchors"],
                reference_tracks=reference["compact"]["reference_tracks"],
                reference_visibility=reference["compact"]["reference_visibility"])
            temporary = stream.name
        os.replace(temporary, path)
        info["write_seconds"] = time.perf_counter()-started
        return reference, info

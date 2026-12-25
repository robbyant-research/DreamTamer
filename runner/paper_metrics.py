"""Native head-view FDCE-MA and four-seed main-table reductions."""
from fractions import Fraction
import io

import numpy as np

from runner.rl.evaluation import summarize_seed_panel


def tracking_frames(frames, fps, backend):
    """The original FDCE rerun decoded the exported H.264 videos."""
    import av
    frames = np.asarray(frames)
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as video:
        stream = video.add_stream("libx264", rate=Fraction(str(fps)).limit_denominator(1000))
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv420p"
        if backend == "genie":
            stream.options = {"crf": "18", "preset": "fast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as video:
        return np.stack([f.to_ndarray(format="rgb24") for f in video.decode(video=0)])


def fdce_ma(reference, prediction):
    ref = np.asarray(reference["reference_tracks"], dtype=np.float64)
    gen = np.asarray(prediction["generated_tracks"], dtype=np.float64)
    if ref.shape != gen.shape:
        raise ValueError("GT and predicted trajectories must cover the same native window")
    rv = reference["reference_visibility"] & np.isfinite(ref).all(-1)
    gv = prediction["generated_visibility"] & np.isfinite(gen).all(-1)
    keep = rv[0] & (rv.mean(0) >= .8) & rv[1:].any(0)
    support = rv[1:] & keep
    if not support.any():
        return 100., 0
    distance = np.linalg.norm((gen[1:] - gen[0]) - (ref[1:] - ref[0]), axis=-1)
    costs = np.where(gv[0] & gv[1:], np.minimum(distance, 100.), 100.)
    return float(costs[support].mean()), int(support.sum())


def model_table(rows, seeds, backend):
    # All visual columns read the same seed chosen by the camera-mean visual reward.
    visual = [dict(r, metrics={k:v for k,v in r["metrics"].items() if k != "fdce"}) for r in rows]
    result = summarize_seed_panel(visual, seeds=seeds, ddof=1)
    if backend != "ctrlworld":
        motion = [dict(r, metrics={"fdce":r["metrics"]["fdce"]}) for r in rows]
        f = summarize_seed_panel(motion, seeds=seeds, worst_metric="fdce", ddof=1)
        for stat in ("mean","worst","variance"):
            result[stat].update(f[stat])
    if backend != "dreamdojo":
        name, left, right = ("wrist","hand_left","hand_right") if backend == "genie" else ("external","external_1","external_2")
        for stat in ("mean","worst","variance"):
            z = result[stat]
            for metric in ("psnr","ssim","lpips"):
                z[f"{name}/{metric}"] = (z[f"{left}/{metric}"] + z[f"{right}/{metric}"]) / 2
    return result

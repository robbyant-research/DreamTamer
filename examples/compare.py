"""Stack native-model and DreamTamer predictions, preserving all frames and FPS."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compare(base, trained, output):
    meta = [json.loads((p / "inference.json").read_text()) for p in (base, trained)]
    for key in ("condition_id", "total_frames", "fps", "inputs_sha256", "seed"):
        if meta[0][key] != meta[1][key]:
            raise ValueError(f"The two runs differ in {key}")
    cameras = meta[0]["camera_order"]
    output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    with ExitStack() as stack:
        containers = [stack.enter_context(av.open(str(p / f"{camera}.mp4")))
                      for p in (base, trained) for camera in cameras]
        first = containers[0].streams.video[0]
        width, height, header = first.width, first.height, 30
        result = stack.enter_context(av.open(str(output), "w"))
        stream = result.add_stream("libx264", rate=first.average_rate)
        stream.width, stream.height = len(cameras)*width, 2*(height+header)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        count = 0
        for frames in zip(*(c.decode(video=0) for c in containers), strict=True):
            grid = Image.new("RGB", (stream.width, stream.height), "#111827")
            draw = ImageDraw.Draw(grid)
            for index, frame in enumerate(frames):
                row, col = divmod(index, len(cameras))
                x, y = col*width, row*(height+header)
                draw.text((x+8, y+4), f"{meta[row]['model']} | {cameras[col]}", font=font, fill="white")
                grid.paste(frame.to_image(), (x, y+header))
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(grid), format="rgb24")):
                result.mux(packet)
            count += 1
        for packet in stream.encode():
            result.mux(packet)
        if count != meta[0]["total_frames"]:
            raise ValueError(f"Expected {meta[0]['total_frames']} frames, got {count}")
    print(f"Saved {count}-frame comparison to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.base, args.trained, args.output)

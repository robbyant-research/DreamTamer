"""Write the example runners' uint8 RGB predictions without changing their FPS."""
from fractions import Fraction

import av


def save_video(path, frames, fps):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=Fraction(str(fps)))
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for rgb in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

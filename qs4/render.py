"""Decode source frames and render into the reference frame's pixel canvas."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np


@dataclass
class VideoFrame:
    index: int
    image: np.ndarray
    pts: int
    time_base: Fraction

    @property
    def timestamp(self):
        return self.pts * self.time_base


def read_video(path):
    """Read display order and retain the exact rational timestamps."""
    with av.open(str(Path(path).resolve())) as container:
        if not container.streams.video:
            raise ValueError("The input has no video stream.")
        previous = None
        size = None
        for i, frame in enumerate(container.decode(video=0)):
            if frame.pts is None or not frame.time_base:
                raise ValueError(f"Frame {i} has no usable timestamp.")
            image = frame.to_ndarray(format="bgr24")
            frame_size = image.shape[:2]
            if size is not None and frame_size != size:
                raise ValueError("Split the input where the video dimensions change.")
            size = frame_size
            decoded = VideoFrame(i, image, frame.pts, Fraction(frame.time_base))
            if previous is not None and decoded.timestamp <= previous:
                raise ValueError(f"Video timestamps must be strictly increasing (frame {i}).")
            previous = decoded.timestamp
            yield decoded


def source_rate(path):
    with av.open(str(Path(path).resolve())) as container:
        if not container.streams.video:
            raise ValueError("The input has no video stream.")
        rate = container.streams.video[0].average_rate
    return rate or Fraction(30)


def render_pixels(image, size, matrix):
    """Warp source pixels into the fixed reference canvas with black padding."""
    if matrix is None:
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    return cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


class VideoWriter:
    """H.264/MP4 writer preserving source timestamp differences exactly."""

    def __init__(self, path, size, rate, time_base):
        self.path = Path(path)
        self.size = tuple(size)
        self.rate = rate
        self.time_base = Fraction(1, time_base.denominator)
        self.timestamps = []

    def __enter__(self):
        if self.path.exists():
            raise FileExistsError(self.path)
        self.partial = self.path.with_suffix(".part.mp4")
        if self.partial.exists():
            raise FileExistsError(self.partial)
        self.container = av.open(str(self.partial), "w", options={
            "movflags": "+faststart", "video_track_timescale": str(self.time_base.denominator),
        })
        self.stream = self.container.add_stream(
            "libx264", rate=self.rate, options={"preset": "veryfast", "crf": "16", "threads": "2"}
        )
        self.stream.width, self.stream.height = self.size
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = self.time_base
        self.stream.codec_context.time_base = self.time_base
        return self

    def add(self, image, timestamp, *, reference=False):
        ticks = timestamp / self.time_base
        if ticks.denominator != 1:
            raise ValueError("Timestamp cannot be represented exactly in the MP4 time base.")
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts, frame.time_base = int(ticks), self.time_base
        if reference:
            frame.pict_type = av.video.frame.PictureType.I
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.timestamps.append(timestamp)

    def __exit__(self, error_type, error, traceback):
        try:
            if error_type is None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()
        if error_type is None:
            with av.open(str(self.partial)) as container:
                timestamps = [f.pts * f.time_base for f in container.decode(video=0)]
            if self.timestamps != timestamps:
                raise ValueError("Encoded timestamps differ from the requested timeline.")
            self.partial.rename(self.path)

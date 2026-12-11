import math
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame_id: int
    frame: np.ndarray
    source_timestamp: float
    received_timestamp: float
    source_fps: float


class Timestamps:
    def __init__(self, fps):
        self.fps = fps
        self.origin = None
        self.last = None

    def file(self, raw_ms, index):
        raw = raw_ms / 1000
        if self.origin is None and math.isfinite(raw) and raw >= 0:
            self.origin = raw - (index / self.fps if self.fps else 0)
        pts = raw - (self.origin or 0)
        if not math.isfinite(raw) or raw < 0 or (self.last is not None and pts <= self.last):
            if not self.fps:
                raise ValueError("Video has neither valid presentation timestamps nor a valid FPS")
            pts = max(index / self.fps, (self.last or 0) + 1 / self.fps)
        self.last = pts
        return pts


class VideoSource:
    def __init__(self, source):
        self.source = source
        self.live = isinstance(source, int) or str(source).lower().startswith(("rtsp://", "rtsps://"))
        self.stop = threading.Event()
        self.updated = threading.Condition()
        self.latest = None
        self.error = None
        self.thread = None

    def __enter__(self):
        if self.live and not isinstance(self.source, int):
            self.cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG,
                                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
        else:
            self.cap = cv2.VideoCapture(self.source if isinstance(self.source, int) else str(self.source))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Unable to open the video or camera source")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and fps > 0 else 0
        count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frames = int(count) if not self.live and math.isfinite(count) and count > 0 else 0
        self.clock = Timestamps(self.fps)
        self.started = time.monotonic()
        if self.live:
            self.thread = threading.Thread(target=self._capture, daemon=True)
            self.thread.start()
        return self

    def _read(self, index):
        ok, frame = self.cap.read()
        received = time.monotonic()
        if not ok or frame is None or not frame.size:
            if self.live:
                raise ValueError("Camera disconnected or timed out")
            if index == 0 or (self.frames and index + 1 < self.frames):
                raise ValueError("Video decoding ended before the expected end of file")
            return None
        timestamp = received - self.started if self.live else self.clock.file(
            self.cap.get(cv2.CAP_PROP_POS_MSEC), index)
        return FramePacket(index, frame, timestamp, received, self.fps)

    def _capture(self):
        try:
            index = 0
            while not self.stop.is_set():
                packet = self._read(index)
                with self.updated:
                    self.latest = packet
                    self.updated.notify_all()
                index += 1
        except Exception as error:
            with self.updated:
                self.error = error
                self.updated.notify_all()
        finally:
            self.cap.release()

    def __iter__(self):
        if self.live:
            index = -1
            while not self.stop.is_set():
                with self.updated:
                    self.updated.wait_for(lambda: self.error or
                                          (self.latest and self.latest.frame_id > index), timeout=4)
                    if self.error:
                        raise self.error
                    packet = self.latest
                if packet is None or packet.frame_id == index:
                    raise ValueError("Camera stopped delivering frames")
                index = packet.frame_id
                yield packet
        else:
            index = 0
            while (packet := self._read(index)) is not None:
                yield packet
                index += 1

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Camera driver did not release the read operation")
        else:
            self.cap.release()


def ffmpeg_path():
    executable = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Install FFmpeg on PATH or install imageio-ffmpeg") from error


class Recorder:
    def __init__(self, path, fps, shape):
        self.path = Path(path)
        self.temp = self.path.with_suffix(".encoding.mp4")
        self.fps = fps
        self.frames = 0
        self.log = self.path.with_suffix(".ffmpeg.log")
        height, width = shape[:2]
        args = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
                "-framerate", str(fps), "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.temp)]
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log)

    def write(self, frame):
        try:
            self.process.stdin.write(frame.tobytes())
            self.frames += 1
        except BrokenPipeError as error:
            raise RuntimeError("FFmpeg stopped while encoding. " + self.log.read_text(errors="replace")) from error

    def close(self, publish):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            if not publish:
                self.process.terminate()
            if self.process.wait(timeout=30) and publish:
                raise RuntimeError("FFmpeg encoding failed. " + self.log.read_text(errors="replace"))
            if publish:
                with VideoSource(self.temp) as source:
                    next(iter(source))
                    if source.frames != self.frames:
                        raise RuntimeError("Encoded frame count does not match frames written")
                self.temp.replace(self.path)
                self.log.unlink(missing_ok=True)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.temp.unlink(missing_ok=True)


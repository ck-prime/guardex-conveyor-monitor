import csv
import json
import logging
import struct
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import psutil

from .analytics import BeltMotion, Counter, Geometry
from .detector import HybridDetector
from .tracker import Tracker
from .video import Recorder, VideoSource

LOG = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, config, frame, fps):
        self.config = config
        h, w = frame.shape[:2]
        scale = min(1., config.processing_width/w)
        self.size = (round(w*scale), round(h*scale))
        self.geometry = Geometry(config, self.size[::-1])
        self.detector = HybridDetector(config)
        self.tracker = Tracker(config, fps)
        self.counter = Counter(self.geometry, config)
        self.belt = BeltMotion(self.geometry, config)
        self.index = 0

    def step(self, packet, processing_fps, total_frames):
        start = time.perf_counter()
        frame = packet.frame
        small = frame if frame.shape[1::-1] == self.size else cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        t = packet.source_timestamp
        detections = self.detector.detect(small, self.geometry.mask, self.index)
        inference_ms = (time.perf_counter()-start)*1000
        tracks = self.tracker.update(detections, t)
        belt = self.belt.measure(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), t,
                                 [d.bbox for d in detections]+[q.bbox for q in tracks]+self.tracker.predicted_boxes(t))
        events, objects = [], []
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            point = np.array([(x1+x2)/2, y2])
            confirmed = track.hits >= self.config.min_hits
            crossing = self.counter.update(track, point, confirmed)
            velocity, confidence = track.velocity.update(t, self.geometry.world([point])[0])
            if crossing:
                event = dict(track_id=track.id, label=track.label, direction=crossing,
                             source_timestamp=t, frame_id=packet.frame_id)
                events.append(event)
                LOG.info("count crossing track=%d direction=%s source_time=%.3f", track.id, crossing, t)
            if not confirmed:
                continue
            longitudinal = None if velocity is None else float(velocity @ self.geometry.world_direction)
            objects.append(dict(track_id=track.id, label=track.label, bbox=track.bbox.tolist(),
                                speed=None if velocity is None else float(np.linalg.norm(velocity)),
                                longitudinal_velocity=longitudinal, unit=self.geometry.unit,
                                slip_velocity=None if longitudinal is None or belt["speed"] is None
                                else longitudinal-belt["speed"], counted=track.id in self.counter.counted,
                                confidence=track.confidence, speed_confidence=confidence, source=track.source))
        count = len(self.counter.counted)
        speeds = [obj["speed"] for obj in objects if obj["speed"] is not None]
        metrics = dict(source_timestamp=t, frame_id=packet.frame_id, total_count=count,
                       progress=min(100, self.index*100/total_frames) if total_frames else None,
                       active_count=len(objects), objects=objects, belt=belt,
                       objects_per_minute=count*60/t if t else None,
                       mean_object_speed=float(np.mean(speeds)) if speeds else None,
                       calibration=dict(is_calibrated=self.geometry.homography is not None,
                                        coordinate_system="belt_plane" if self.geometry.homography is not None else "processing_image"),
                       performance=dict(source_fps=packet.source_fps, processing_fps=processing_fps,
                                        inference_ms=inference_ms,
                                        latency_ms=(time.monotonic()-packet.received_timestamp)*1000))
        self.annotate(frame, metrics)
        self.index += 1
        return metrics, events

    def annotate(self, frame, metrics):
        scale = np.asarray(frame.shape[1::-1])/np.asarray(self.size)

        def point(p):
            return tuple(np.rint(p*scale).astype(int))

        def label(value, xy, size=.53):
            cv2.putText(frame, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.putText(frame, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (245, 250, 250), 1, cv2.LINE_AA)

        g = self.geometry
        cv2.polylines(frame, [np.int32(g.roi*scale)], True, (170, 140, 55), 2, cv2.LINE_AA)
        cv2.line(frame, point(g.line[0]), point(g.line[1]), (32, 221, 250), 2, cv2.LINE_AA)
        middle = g.line.mean(axis=0)
        cv2.arrowedLine(frame, point(middle), point(middle+g.direction*40), (32, 221, 250), 2)
        for obj in metrics["objects"]:
            box = np.array(obj["bbox"])
            x, y = point(box[:2])
            cv2.rectangle(frame, (x, y), point(box[2:]), (90, 219, 145), 2)
            speed = "--" if obj["speed"] is None else f"{obj['speed']:.1f} {obj['unit']}"
            source = " "+obj["source"] if self.config.debug else ""
            label(f"#{obj['track_id']} {obj['label']} {speed}{source}", (max(3, x), max(17, y-6)))
        belt = metrics["belt"]
        value = "unavailable" if belt["speed"] is None else f"{belt['speed']:.1f} {belt['unit']}"
        calibration = "calibrated" if g.homography is not None else "uncalibrated"
        label(f"Count {metrics['total_count']}   Belt {value}   {belt['state']}   {calibration}", (12, 25), .66)
        label(f"{metrics['source_timestamp']:.2f}s   {metrics['performance']['processing_fps']:.1f} processing FPS", (12, 50))
        if self.config.debug:
            for p, v in zip(self.belt.points, self.belt.vectors):
                cv2.arrowedLine(frame, point(p), point(p+v*3), (20, 120, 255), 1)
            foreground = self.detector.foreground
            if foreground and foreground.mask is not None:
                overlay = cv2.resize(foreground.mask, frame.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                contours, _ = cv2.findContours(overlay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame, contours, -1, (240, 150, 60), 1)
            label(f"Belt confidence {belt['confidence']:.2f}   Features {belt['valid_features']}", (12, 73))


FRAME_COLUMNS = ("frame_id", "source_timestamp", "playback_timestamp", "total_count", "active_count",
                 "belt_speed", "belt_unit", "belt_state", "belt_confidence", "valid_features",
                 "processing_fps", "inference_ms")
EVENT_COLUMNS = ("frame_id", "source_timestamp", "track_id", "label", "direction")


def run(source, config, folder, *, record=True, realtime=False, cancel=None, ready=None, publish=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cancel = cancel or threading.Event()
    ready = ready or threading.Event()
    if publish is None:
        ready.set()
    start = time.perf_counter()
    active_time = 0.
    n = 0
    belt_available = 0
    timing_histogram = np.zeros(60001, dtype=np.int64)
    last = None
    recorder = None
    pipeline = None
    playback_fps = None
    variable_rate = False
    previous_timestamp = None
    previous_frame_id = None
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    wall_start = time.monotonic()
    cv2.setNumThreads(2)
    try:
        with ExitStack() as stack:
            video = stack.enter_context(VideoSource(source))
            frames_file = stack.enter_context((folder/"frame_metrics.csv").open("w", newline="", encoding="utf-8"))
            event_file = stack.enter_context((folder/"counting_events.csv").open("w", newline="", encoding="utf-8"))
            json_file = stack.enter_context((folder/"metrics.json").open("w", encoding="utf-8"))
            json_index = stack.enter_context((folder/"metrics.index").open("wb"))
            frames = csv.DictWriter(frames_file, FRAME_COLUMNS)
            events = csv.DictWriter(event_file, EVENT_COLUMNS)
            frames.writeheader()
            events.writeheader()
            json_file.write("[")
            for packet in video:
                wait_started = time.monotonic()
                while not cancel.is_set() and not ready.wait(.1):
                    pass
                if cancel.is_set():
                    break
                if time.monotonic()-wait_started > .01:
                    wall_start += time.monotonic()-wait_started
                if realtime and not video.live:
                    behind = time.monotonic()-wall_start-packet.source_timestamp
                    if pipeline and not record and behind > .12 and packet.frame_id < video.frames-1:
                        continue
                    if cancel.wait(max(0, wall_start+packet.source_timestamp-time.monotonic())):
                        break
                if pipeline is None:
                    pipeline = Pipeline(config, packet.frame, video.fps)
                    playback_fps = video.fps or 30.
                    wall_start = time.monotonic() - packet.source_timestamp
                    if record:
                        recorder = Recorder(folder/"annotated.mp4", playback_fps, packet.frame.shape)
                tick = time.perf_counter()
                last, crossings = pipeline.step(packet, n/active_time if active_time else 0, video.frames)
                if not video.live and previous_timestamp is not None:
                    expected_dt = (packet.frame_id-previous_frame_id)/playback_fps
                    variable_rate |= abs(packet.source_timestamp-previous_timestamp-expected_dt) > .002
                previous_timestamp = packet.source_timestamp
                previous_frame_id = packet.frame_id
                last["playback_timestamp"] = n/playback_fps
                if recorder:
                    recorder.write(packet.frame)
                belt = last["belt"]
                frames.writerow({key: last[key] for key in FRAME_COLUMNS[:5]} |
                                {"belt_speed": belt["speed"], "belt_unit": belt["unit"],
                                 "belt_state": belt["state"], "belt_confidence": belt["confidence"],
                                 "valid_features": belt["valid_features"]} |
                                {key: last["performance"][key] for key in FRAME_COLUMNS[-2:]})
                events.writerows(crossings)
                json_file.write(",\n" if n else "\n")
                json_index.write(struct.pack("<Q", json_file.tell()))
                json_file.write(json.dumps(last, allow_nan=False))
                belt_available += belt["speed"] is not None
                latency = last["performance"]["inference_ms"]
                timing_histogram[min(len(timing_histogram)-1, round(latency))] += 1
                n += 1
                if n % 8 == 0:
                    peak_rss = max(peak_rss, process.memory_info().rss)
                active_time += time.perf_counter()-tick
                if publish:
                    publish(last, packet.frame)
            json_file.write("\n]\n")
        if recorder:
            recorder.close(n > 0 and not cancel.is_set())
    except BaseException:
        if recorder and recorder.process.poll() is None:
            recorder.close(False)
        raise
    cumulative = timing_histogram.cumsum()
    wall = time.perf_counter()-start
    summary = dict(frames=n, elapsed_seconds=wall, processing_fps=n/active_time if active_time else 0,
                   wall_fps=n/wall if wall else 0, source_fps=video.fps, playback_fps=playback_fps,
                   sampled_peak_rss_mib=round(peak_rss/1024**2, 1),
                   variable_source_timing=bool(variable_rate),
                   detector=pipeline.detector.mode if pipeline else None,
                   tracker=pipeline.tracker.name if pipeline else None, backend=config.backend,
                   processing_size=pipeline.size if pipeline else None,
                   total_count=last["total_count"] if last else 0,
                   inference_median_ms=int(np.searchsorted(cumulative, n*.5)) if n else None,
                   inference_p95_ms=int(np.searchsorted(cumulative, n*.95)) if n else None,
                   belt_availability=belt_available/n if n else 0,
                   cancelled=cancel.is_set())
    (folder/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


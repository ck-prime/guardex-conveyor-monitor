import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .analytics import ObjectVelocity
from .detector import overlaps

LOG = logging.getLogger(__name__)


@dataclass
class Track:
    id: int
    bbox: np.ndarray
    label: str
    confidence: float
    source: str
    last_seen: float
    velocity: ObjectVelocity
    hits: int = 0
    side: int | None = None
    side_point: np.ndarray | None = None
    motion: np.ndarray = field(default_factory=lambda: np.zeros(2))


class Tracker:
    def __init__(self, config, fps):
        self.config = config
        self.tracks = {}
        self.next_id = 1
        self.byte = None
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
        except (ImportError, OSError) as error:
            LOG.warning("ByteTrack unavailable, using motion/IoU assignment: %s", error)
        else:
            args = SimpleNamespace(track_high_thresh=.24, track_low_thresh=.08,
                                   new_track_thresh=.24, track_buffer=max(1, round(config.max_lost_seconds*30)),
                                   match_thresh=.82, fuse_score=False)
            self.byte = BYTETracker(args, frame_rate=max(1, round(fps or 24)))
        self.name = "ByteTrack" if self.byte else "motion/IoU"

    def _fallback(self, detections, time):
        boxes = np.asarray([d.bbox for d in detections]).reshape(-1, 4)
        tracks = list(self.tracks.values())
        cost = np.full((len(tracks), len(boxes)), 10.)
        for row, track in enumerate(tracks):
            predicted = track.bbox + np.tile(track.motion * (time-track.last_seen), 2)
            iou, _ = overlaps(predicted, boxes)
            distance = np.linalg.norm((boxes[:, :2]+boxes[:, 2:]-predicted[:2]-predicted[2:])*.5, axis=1)
            scale = max(15, np.linalg.norm(predicted[2:]-predicted[:2])*.7)
            cost[row] = np.where((distance < scale) | (iou > .1), 1-iou+distance/scale*.3, 10)
        rows, cols = linear_sum_assignment(cost)
        matches = {col: tracks[row].id for row, col in zip(rows, cols) if cost[row, col] < 2}
        for index, detection in enumerate(detections):
            if index not in matches:
                matches[index] = self.next_id
                self.next_id += 1
            yield matches[index], index, detection.bbox

    def update(self, detections, timestamp):
        for key in list(self.tracks):
            if timestamp - self.tracks[key].last_seen > self.config.max_lost_seconds:
                del self.tracks[key]
        if self.byte:
            boxes = np.asarray([d.bbox for d in detections], dtype=np.float32).reshape(-1, 4)
            xywh = np.concatenate(((boxes[:, :2]+boxes[:, 2:])*.5, boxes[:, 2:]-boxes[:, :2]), axis=1)
            data = SimpleNamespace(xywh=xywh, conf=np.asarray([d.confidence for d in detections]),
                                   cls=np.zeros(len(detections)))
            matches = [(int(row[4]), int(row[-1]), row[:4]) for row in self.byte.update(data)]
        else:
            matches = list(self._fallback(detections, timestamp))
        active = []
        for key, index, box in matches:
            detection = detections[index]
            track = self.tracks.get(key)
            if track is None:
                track = Track(key, box, detection.class_name, detection.confidence, detection.source,
                              timestamp, ObjectVelocity(self.config.max_object_speed))
                self.tracks[key] = track
            elif timestamp > track.last_seen:
                delta = ((box[:2]+box[2:])-(track.bbox[:2]+track.bbox[2:]))*.5
                track.motion = .65*track.motion + .35*delta/(timestamp-track.last_seen)
            if detection.class_name != "object":
                track.label = detection.class_name
            track.bbox, track.last_seen = box, timestamp
            track.confidence, track.source = detection.confidence, detection.source
            track.hits += 1
            active.append(track)
        return active

    def predicted_boxes(self, timestamp):
        return [track.bbox + np.tile(track.motion*(timestamp-track.last_seen), 2)
                for track in self.tracks.values() if 0 < timestamp-track.last_seen <= .2]


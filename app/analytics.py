from collections import deque

import cv2
import numpy as np

from .config import DIRECTIONS


class Geometry:
    def __init__(self, config, shape):
        h, w = shape[:2]
        self.scale = np.array([w - 1, h - 1])
        self.roi = self.polygon(config.roi)
        self.line = np.asarray(config.line) * self.scale
        self.mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(self.mask, [self.roi], 255)
        self.belt = self.mask.copy()
        if config.belt_roi:
            self.belt[:] = 0
            cv2.fillPoly(self.belt, [self.polygon(config.belt_roi)], 255)
            self.belt &= self.mask
        self.belt = cv2.erode(self.belt, np.ones((13, 13), np.uint8))
        self.direction = np.array(DIRECTIONS[config.direction], dtype=float)
        self.homography = None
        if config.calibration_points:
            length, width = config.length_cm, config.width_cm
            self.homography = cv2.getPerspectiveTransform(
                np.float32(np.asarray(config.calibration_points) * self.scale),
                np.float32([(0, 0), (length, 0), (length, width), (0, width)]))
            if not np.isfinite(self.homography).all() or np.linalg.matrix_rank(self.homography) != 3:
                raise ValueError("Degenerate camera calibration")
            # Calibration edges define the belt direction on the world plane.
            self.world_direction = np.array([1., 0.])
        else:
            self.world_direction = self.direction.copy()
        self.unit = "cm/s" if self.homography is not None else "px/s"

    def polygon(self, points):
        return np.rint(np.asarray(points) * self.scale).astype(np.int32)

    def world(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if self.homography is None:
            return points
        return cv2.perspectiveTransform(points[None], self.homography)[0]


class Counter:
    def __init__(self, geometry, config):
        self.a, self.b = geometry.line
        d = self.b - self.a
        self.tangent = d / np.linalg.norm(d)
        self.length = np.linalg.norm(d)
        self.normal = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if self.normal @ geometry.direction < 0:
            self.normal *= -1
        self.margin = config.hysteresis * np.linalg.norm(geometry.scale)
        self.reverse = config.count_reverse
        self.counted = set()

    def update(self, track, point, confirmed):
        distance = (point - self.a) @ self.normal
        side = int(distance > self.margin) - int(distance < -self.margin)
        if not side:
            return None
        if track.side is None:
            track.side = side
        if side == track.side:
            track.side_point = point
        if track.id in self.counted:
            return None
        if side != track.side:
            can_count = track.side == -1 or self.reverse
            upstream = track.side_point
            old_distance = (upstream-self.a) @ self.normal
            fraction = old_distance/(old_distance-distance)
            along = (upstream+fraction*(point-upstream)-self.a) @ self.tangent
            if not -self.margin <= along <= self.length+self.margin:
                track.side, track.side_point = side, point
                return None
            if can_count and confirmed:
                self.counted.add(track.id)
                return "forward" if side > 0 else "reverse"
            if not can_count:
                track.side, track.side_point = side, point
        return None


class ObjectVelocity:
    def __init__(self, max_speed):
        self.history = deque(maxlen=32)
        self.max_speed = max_speed

    def update(self, timestamp, point):
        point = np.asarray(point)
        if self.history:
            old_t, old_point = self.history[-1]
            dt = timestamp - old_t
            if dt <= 0:
                return None, 0.
            if dt > .5:
                self.history.clear()
            elif np.linalg.norm(point - old_point) / dt > self.max_speed:
                return None, 0.
        self.history.append((timestamp, point))
        while self.history and timestamp - self.history[0][0] > .4:
            self.history.popleft()
        velocities = [(point - p) / (timestamp - t) for t, p in self.history
                      if timestamp - t >= .065]
        if not velocities:
            return None, 0.
        return np.median(velocities, axis=0), min(1., len(velocities) / 5)


class BeltMotion:
    def __init__(self, geometry, config):
        self.geometry = geometry
        self.config = config
        self.previous = None
        self.history = deque(maxlen=60)
        self.points = np.empty((0, 2))
        self.vectors = np.empty((0, 2))
        self.state = "INITIALIZING"

    def measure(self, gray, time, boxes):
        mask = self.geometry.belt.copy()
        h, w = mask.shape
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(mask, (max(0, int(x1)-12), max(0, int(y1)-12)),
                          (min(w-1, int(x2)+12), min(h-1, int(y2)+12)), 0, -1)
        previous, self.previous = self.previous, (gray, time, mask)
        self.points = self.vectors = np.empty((0, 2))
        result = dict(speed=None, unit=self.geometry.unit, confidence=0.,
                      state="UNKNOWN", valid_features=0)
        if previous is None:
            return result | {"state": "INITIALIZING"}
        old, old_time, old_mask = previous
        dt = time - old_time
        if not 0 < dt <= .5:
            return result
        seed = cv2.goodFeaturesToTrack(old, 150, .015, 9, mask=old_mask, blockSize=5)
        if seed is None:
            self.history.clear()
            return result
        options = dict(winSize=(21, 21), maxLevel=2)
        end, good, error = cv2.calcOpticalFlowPyrLK(old, gray, seed, None, **options)
        if end is None:
            return result
        back, back_good, _ = cv2.calcOpticalFlowPyrLK(gray, old, end, None, **options)
        if back is None:
            return result
        start, end, back = (p.reshape(-1, 2) for p in (seed, end, back))
        x, y = np.rint(end).astype(int).T
        valid = ((good.ravel() > 0) & (back_good.ravel() > 0) &
                 (error.ravel() < 18) & (np.linalg.norm(back-start, axis=1) < .75) &
                 (x >= 0) & (y >= 0) & (x < w) & (y < h) &
                 (mask[np.clip(y, 0, h-1), np.clip(x, 0, w-1)] > 0))
        start, end = start[valid], end[valid]
        if not len(start):
            return result
        velocity = (self.geometry.world(end) - self.geometry.world(start)) / dt
        direction = self.geometry.world_direction
        longitudinal = velocity @ direction
        lateral = velocity @ np.array([-direction[1], direction[0]])
        longitudinal_median = np.median(longitudinal)
        mad = np.median(np.abs(longitudinal - longitudinal_median))
        threshold = self.config.belt_stop_speed
        keep = ((np.abs(longitudinal-longitudinal_median) <= max(threshold, 3*mad)) &
                (np.abs(lateral) <= max(threshold*2, abs(longitudinal_median)*.35)))
        support = longitudinal[keep]
        self.points, self.vectors = start[keep], end[keep] - start[keep]
        confidence = min(1., len(support)/max(self.config.min_features*2, 1)) * len(support)/len(seed)
        result.update(valid_features=len(support), confidence=float(confidence))
        if (len(support) < self.config.min_features or confidence < .25 or
                np.ptp(start[keep] @ self.geometry.direction) < .08 * max(w, h)):
            self.history.clear()
            self.state = "UNKNOWN"
            return result
        self.history.append((time, float(np.median(support))))
        while time - self.history[0][0] > self.config.belt_smoothing:
            self.history.popleft()
        values = [v for _, v in self.history]
        speed = float(np.median(values))
        stopped = abs(speed) <= threshold * (1.25 if self.state == "STOPPED" else .75)
        slowing = len(values) >= 4 and values[0] - values[-1] > max(threshold, abs(values[0])*.25)
        self.state = ("STOPPED" if stopped else "REVERSE" if speed < 0 else
                      "SLOWING" if slowing else "RUNNING")
        return result | dict(speed=speed, state=self.state)


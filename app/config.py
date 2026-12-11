import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
Point = tuple[float, float]
Direction = Literal["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"]
DIRECTIONS = {"left_to_right": (1, 0), "right_to_left": (-1, 0),
              "top_to_bottom": (0, 1), "bottom_to_top": (0, -1)}


class Config(BaseModel):
    roi: list[Point] = [(0, .2), (1, .2), (1, .85), (0, .85)]
    belt_roi: list[Point] | None = None
    line: tuple[Point, Point] = ((.5, .2), (.5, .85))
    direction: Direction = "left_to_right"
    calibration_points: list[Point] | None = None
    length_cm: float | None = Field(None, gt=0, le=1e6)
    width_cm: float | None = Field(None, gt=0, le=1e6)
    mode: Literal["auto", "hybrid", "yolo", "foreground"] = "auto"
    backend: Literal["pytorch", "onnx"] = "pytorch"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    onnx_threads: int = Field(4, ge=1, le=16)
    image_size: int = Field(416, ge=160, le=960, multiple_of=32)
    processing_width: int = Field(960, ge=160, le=1920)
    confidence: float = Field(.25, gt=0, lt=1)
    iou: float = Field(.45, gt=0, lt=1)
    interval: int = Field(1, ge=1, le=10)
    history: int = Field(300, ge=10, le=3000)
    min_area_ratio: float = Field(.001, gt=0, lt=.1)
    max_area_ratio: float = Field(.35, gt=0, lt=1)
    max_lost_seconds: float = Field(1, gt=0, le=5)
    min_hits: int = Field(3, ge=2, le=20)
    hysteresis: float = Field(.012, gt=0, lt=.15)
    count_reverse: bool = False
    max_object_speed: float = Field(2500, gt=0, le=1e6)
    min_features: int = Field(8, ge=4, le=100)
    belt_stop_speed: float = Field(3, gt=0, le=100)
    belt_smoothing: float = Field(.4, gt=0, le=2)
    jpeg_quality: int = Field(75, ge=20, le=95)
    metrics_hz: int = Field(5, ge=1, le=10)
    debug: bool = False

    @field_validator("roi", "belt_roi", "line", "calibration_points")
    @classmethod
    def normalized(cls, points):
        if points is not None and any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in points):
            raise ValueError("Coordinates must be normalized between zero and one")
        return points

    @model_validator(mode="after")
    def geometry(self):
        for polygon in (self.roi, self.belt_roi):
            if polygon is not None and (not 3 <= len(polygon) <= 32 or
                    abs(cv2.contourArea(np.float32(polygon))) < .0001):
                raise ValueError("ROI requires a polygon with nonzero area")
        a, b = np.asarray(self.line)
        normal = np.array([b[1]-a[1], a[0]-b[0]])
        if abs(normal @ DIRECTIONS[self.direction]) < .001:
            raise ValueError("The counting line must intersect the movement direction")
        fields = (self.calibration_points, self.length_cm, self.width_cm)
        if any(x is not None for x in fields):
            if any(x is None for x in fields):
                raise ValueError("Provide four calibration points and both physical dimensions")
            p = np.float32(self.calibration_points)
            if len(p) != 4 or not cv2.isContourConvex(p) or cv2.contourArea(p) < .0001:
                raise ValueError("Calibration points must form a convex quadrilateral in perimeter order")
        if self.min_area_ratio >= self.max_area_ratio:
            raise ValueError("Minimum foreground area must be smaller than maximum")
        return self


def read_config(path=None):
    preset = Path(path) if path is not None else ROOT / "configs/default.json"
    return Config.model_validate_json(preset.read_text(encoding="utf-8"))


def save_config(config, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")
    temporary.replace(path)


import ast
import logging
import os
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .config import ROOT

LOG = logging.getLogger(__name__)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models/settings"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


@dataclass
class Detection:
    bbox: np.ndarray
    confidence: float
    class_id: int = -1
    class_name: str = "object"
    source: str = "foreground"
    mask: np.ndarray | None = None


def overlaps(box, boxes):
    top = np.maximum(box[:2], boxes[:, :2])
    bottom = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(bottom-top, 0), axis=1)
    area = np.prod(box[2:]-box[:2])
    other = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
    return intersection / np.maximum(area+other-intersection, 1), intersection / np.maximum(np.minimum(area, other), 1)


class BaseDetector:
    def detect(self, frame, roi_mask):
        raise NotImplementedError


@lru_cache(maxsize=2)
def load_model(backend, onnx_threads=4):
    path = ROOT / "models" / ("yolo11n.onnx" if backend == "onnx" else "yolo11n.pt")
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run scripts/download_models.py or scripts/export_onnx.py")
    if backend == "onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = onnx_threads
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return YOLO(str(path), task="detect")


class YoloDetector(BaseDetector):
    def __init__(self, config):
        self.config = config
        self.model = load_model(config.backend, config.onnx_threads if config.backend == "onnx" else 4)
        self.device = config.device
        if config.backend == "onnx":
            self.names = ast.literal_eval(self.model.get_modelmeta().custom_metadata_map["names"])
        elif self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _predict(self, crop):
        if self.config.backend == "pytorch":
            result = self.model.predict(crop, imgsz=self.config.image_size,
                                        conf=self.config.confidence, iou=self.config.iou,
                                        agnostic_nms=True, device=self.device, verbose=False)[0]
            return (result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                    result.boxes.cls.cpu().numpy(), result.names)
        height, width = crop.shape[:2]
        size = self.config.image_size
        ratio = size / max(height, width)
        resized = cv2.resize(crop, (round(width*ratio), round(height*ratio)))
        dh, dw = ((-dimension) % 32 for dimension in resized.shape[:2])
        top, left = dh//2, dw//2
        padded = cv2.copyMakeBorder(resized, top, dh-top, left, dw-left,
                                    cv2.BORDER_CONSTANT, value=(114,114,114))
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2,0,1)[None], dtype=np.float32)/255.
        raw = self.model.run(None, {self.model.get_inputs()[0].name: tensor})[0][0].T
        scores = raw[:, 4:].max(axis=1)
        keep = scores >= self.config.confidence
        xywh, scores, classes = raw[keep, :4].copy(), scores[keep], raw[keep, 4:].argmax(axis=1)
        xywh[:, :2] -= xywh[:, 2:]/2
        ids = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(),
                                        self.config.confidence, self.config.iou), dtype=int).reshape(-1)[:300]
        boxes = xywh[ids].copy()
        boxes[:, 2:] += boxes[:, :2]
        boxes = (boxes-[left,top,left,top])/ratio
        boxes = np.clip(boxes, [0,0,0,0], [width,height,width,height])
        return boxes, scores[ids], classes[ids], self.names

    def detect(self, frame, roi_mask):
        x, y, w, h = cv2.boundingRect(roi_mask)
        # Keep context above the belt for upright objects.
        y0 = max(0, y-int(h*.65))
        boxes, scores, classes, names = self._predict(frame[y0:y+h, x:x+w])
        detections = []
        for box, score, cls in zip(boxes, scores, classes):
            box = box + [x, y0, x, y0]
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cx = np.clip((x1+x2)//2, 0, roi_mask.shape[1]-1)
            cy = np.clip(y2-2, 0, roi_mask.shape[0]-1)
            if roi_mask[cy, cx] or np.count_nonzero(roi_mask[y1:y2, x1:x2]) > (x2-x1)*(y2-y1)*.45:
                detections.append(Detection(box, float(score), int(cls), names[int(cls)], "yolo"))
        return detections


class ForegroundDetector(BaseDetector):
    def __init__(self, config):
        self.config = config
        self.background = cv2.createBackgroundSubtractorMOG2(config.history, 20, True)
        self.index = 0
        self.mask = None

    def detect(self, frame, roi_mask):
        x, y, w, h = cv2.boundingRect(roi_mask)
        image = cv2.GaussianBlur(frame[y:y+h, x:x+w], (5, 5), 0)
        roi = roi_mask[y:y+h, x:x+w]
        moving = self.background.apply(image, learningRate=-1 if self.index < 2 else .003)
        self.index += 1
        # Typical belt color for each image column, estimated only inside the ROI.
        # A spatial median handles the first frame even with an item on the belt.
        if self.index == 1:
            masked = np.ma.array(image, mask=np.broadcast_to((roi == 0)[..., None], image.shape))
            median = np.ma.median(masked, axis=0).filled(0).astype(np.float32)
            self.reference = cv2.blur(median[None], (15, 1))[0]
        contrast = np.max(np.abs(image.astype(np.float32)-self.reference[None]), axis=2)
        if self.index <= 3:
            visible = contrast > 30
        else:
            visible = ((moving == 255) & (contrast > 12)) | (contrast > 45)
        segmented = (visible * 255).astype(np.uint8) & roi
        segmented = cv2.morphologyEx(segmented, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        segmented = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) & roi
        self.mask = np.zeros(roi_mask.shape, np.uint8)
        self.mask[y:y+h, x:x+w] = segmented
        n, _, stats, _ = cv2.connectedComponentsWithStats(segmented)
        area = cv2.countNonZero(roi)
        found = []
        for left, top, width, height, pixels in stats[1:n]:
            if (area*self.config.min_area_ratio <= pixels <= area*self.config.max_area_ratio
                    and width >= 8 and height >= 8 and pixels/(width*height) >= .18):
                found.append(Detection(np.array([x+left, y+top, x+left+width, y+top+height]), .53))
        return found


class HybridDetector:
    def __init__(self, config):
        self.foreground = ForegroundDetector(config) if config.mode != "yolo" else None
        self.yolo = None
        self.interval = config.interval
        if config.mode != "foreground":
            try:
                self.yolo = YoloDetector(config)
            except (ImportError, FileNotFoundError, OSError) as error:
                if config.mode != "auto":
                    raise
                LOG.warning("YOLO unavailable, using foreground detection: %s", error)
        self.mode = ("hybrid" if self.foreground else "yolo") if self.yolo else "foreground"

    def detect(self, frame, mask, index):
        generic = self.foreground.detect(frame, mask) if self.foreground else []
        if not self.yolo or index % self.interval:
            return generic
        semantic = self.yolo.detect(frame, mask)
        if not semantic:
            return generic
        boxes = np.asarray([d.bbox for d in semantic])
        for detection in generic:
            iou, containment = overlaps(detection.bbox, boxes)
            if not np.any((iou > .23) | (containment > .66)):
                semantic.append(detection)
        return semantic


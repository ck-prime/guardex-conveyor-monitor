import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Config
from app.detector import YoloDetector, load_model

if __name__ == "__main__":
    model = load_model("pytorch")
    path = model.export(format="onnx", imgsz=416, dynamic=True, simplify=False, opset=17, device="cpu")
    exported = YoloDetector(Config(backend="onnx"))
    image = np.zeros((416,416,3), np.uint8)
    output = exported.detect(image, np.full((416,416),255,np.uint8))
    if not isinstance(output, list):
        raise RuntimeError("ONNX inference verification failed")
    print(path)


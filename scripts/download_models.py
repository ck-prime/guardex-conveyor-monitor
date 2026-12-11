"""Download the single pretrained model used by the detector."""
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo11n.pt"
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"

if __name__ == "__main__":
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(exist_ok=True)
        temporary = WEIGHTS.with_suffix(".download")
        try:
            with urllib.request.urlopen(URL, timeout=45) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            if temporary.stat().st_size < 1_000_000:
                raise RuntimeError("Model download is incomplete")
            temporary.replace(WEIGHTS)
        finally:
            temporary.unlink(missing_ok=True)
    print(WEIGHTS)


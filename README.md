# Guardex AI Conveyor Monitor

Guardex measures directional object count, each tracked object's speed, and conveyor surface speed from a video file, backend webcam, or RTSP feed. It runs locally on a CPU. The sample profile uses pixel-space measurements because the belt dimensions are unknown.

## Install and start

Use Python 3.11 or 3.12. Python 3.12.10 was used for the Windows verification.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
python -m pip install -r requirements.txt
python scripts/download_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Linux, WSL, or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. The included FFmpeg dependency supplies a binary on supported platforms. If necessary, install FFmpeg with libx264 on PATH or set `FFMPEG_BINARY` to its executable. The server uses one application worker. `GUARDEX_DATA_DIR` selects where it stores uploads, output, and the saved default configuration.

Run the downloaded CPU runtime in this workspace with `.\.runtime\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.

## Dashboard

Choose **Sample video** or upload an MP4, AVI, MOV, MKV, or WebM file supported by OpenCV. Uploading a byte-identical copy of the sample selects its inspected geometry automatically. Use **Process video** to preserve all source frames and produce an annotated H.264 MP4. The standard video player synchronizes the count and measurements to playback position. Use **Replay in real time**, **Webcam**, or **RTSP camera** for MJPEG and WebSocket updates. Webcam index 0 refers to a camera attached to the Python host. **Record live output** saves an annotated video for that session.

Load a reference image in the configuration panel to set the conveyor polygon, belt-only motion polygon, counting line, and optional physical calibration. The sample selection uses its own geometry. **Save as default** writes JSON for subsequent generic videos and cameras. Sessions take a snapshot of the configuration at creation. See [Calibration](docs/calibration.md).

## CLI and tests

For the sample commands, place the assignment clip named sample_video.mp4 beside cli.py. You can also pass your own video path to --source.

```text
python cli.py inspect --source sample_video.mp4
python cli.py process --source sample_video.mp4 --config configs/sample_video.json --output outputs/demo
python cli.py live --source 0 --config configs/default.json
python cli.py live --source sample_video.mp4 --realtime
python cli.py benchmark --source sample_video.mp4
python -m pytest -q
```

`live` works headlessly. Add `--record` to save video. Processing creates `annotated.mp4`, `metrics.json`, `frame_metrics.csv`, `counting_events.csv`, and `summary.json` in the selected folder. The bundled-runtime test command is `.\.runtime\python.exe -m pytest -q --basetemp=outputs/pytest-local`.

## How it works

The pipeline acquires timestamped frames and processes a normalized belt ROI. YOLO11n supplies semantic boxes. Foreground segmentation adds generic detections for objects beyond COCO's classes. The detector fuses both streams before class-agnostic association in ByteTrack. A confirmed track counts once after moving through both sides of the line's hysteresis band. Object velocity comes from median displacement over source timestamp intervals, using the box's bottom center as a contact-point estimate.

An independent Lucas–Kanade estimator tracks corners on the exposed belt. It excludes detected object boxes, filters rebounds and inconsistent motion, maps feature displacements through the same coordinate system, and estimates signed longitudinal speed from the surviving features. When the belt lacks trackable texture, speed is unavailable. Paint or attach trackable belt markers where suitable for your equipment and measurement procedure.

Install `requirements-onnx.txt` and run `python scripts/export_onnx.py` for the optional CPU ONNX backend. Set `"backend": "onnx"` and optionally `"onnx_threads"` in JSON. The detector downloads no model at startup. The model script fetches only the official YOLO11n COCO weights from [Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Ultralytics lists AGPL-3.0 and Enterprise licensing for YOLO11. [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)

See the [benchmark](docs/benchmark.md), [architecture](docs/architecture.md), and [known limitations](docs/limitations.md). Future work includes validating a calibrated installation with a tachometer, testing heavily occluded items across different belt finishes, and benchmarking camera capture under varied lighting.

## Repository

```
app/
  main.py              FastAPI, sessions, uploads, streams and downloads
  config.py            Validated settings and JSON profiles
  video.py             File and camera acquisition, timestamps and FFmpeg
  detector.py          YOLO11n, foreground segmentation and fusion
  tracker.py           ByteTrack adapter and fallback association
  analytics.py         Geometry, crossing, object velocity and belt flow
  pipeline.py          Orchestration, annotation, recording and exports
  static/              HTML, CSS and JavaScript dashboard
configs/               Generic and inspected sample profiles
docs/                  Architecture, calibration, limitations and benchmark
scripts/               Inspection, model download and ONNX export
tests/                 Estimator and API integration tests
cli.py                 Headless inspection, processing, replay and benchmark
sample_video.mp4       Source footage
outputs/demo/          Verified annotated sample and measurements
```

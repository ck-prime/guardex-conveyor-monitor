# Sample benchmark

Measured 10 December 2026 on Windows 11 build 26300 with an Intel Core i5-1155G7 (8 logical processors), Python 3.12.10, OpenCV 4.12.0, PyTorch 2.7.1 CPU, Ultralytics 8.3.161 ByteTrack, and optional ONNX Runtime 1.22.1. The unchanged sample is 1280 × 720 at 24 FPS, with 240 decoded frames and a 10.00-second duration. The CV pipeline resized it to 960 × 540. The H.264 demonstration export kept the original resolution and frame rate.

## Offline experiment

Each row processed all 240 frames. Wall time includes acquisition, initialization, and metric exports. Demo timing also includes H.264 encoding. Detector latency includes crop and preprocessing, foreground segmentation where enabled, and YOLO inference where scheduled. The inference latency histogram has one-millisecond resolution. RSS is the highest Python working set sampled every eight frames and excludes the FFmpeg subprocess. The matrix ran in one process, with some overlap from test and export jobs, so timing and RSS can vary between rows.

| Detector | Backend | YOLO size / interval | Wall time (s) | Wall FPS | Active FPS | Detector p50 / p95 (ms) | Sampled RSS (MiB) | Count | Belt availability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Foreground | OpenCV | — | 13.75 | 17.46 | 20.94 | 28 / 34 | 317.2 | 3 | 22.5% |
| YOLO | PyTorch | 416 / 1 | 22.30 | 10.76 | 11.29 | 45 / 77 | 420.6 | 3 | 52.9% |
| Hybrid | PyTorch | 320 / 1 | 41.74 | 5.75 | 5.89 | 95 / 336 | 461.0 | 4 | 15.4% |
| Hybrid | PyTorch | 416 / 1 | 60.31 | 3.98 | 4.06 | 129 / 603 | 459.0 | 4 | 20.8% |
| Hybrid | PyTorch | 640 / 1 | 36.77 | 6.53 | 6.68 | 108 / 169 | 497.5 | 4 | 5.4% |
| Hybrid | PyTorch | 416 / 2 | 28.23 | 8.50 | 8.82 | 65 / 116 | 499.1 | 4 | 18.3% |
| Hybrid | PyTorch | 416 / 3 | 21.17 | 11.34 | 11.77 | 48 / 82 | 499.3 | 4 | 18.8% |
| Hybrid | ONNX CPU | 416 / 3 | 19.31 | 12.43 | 14.36 | 43 / 65 | 360.7 | 4 | 18.8% |
| Hybrid demo | PyTorch | 416 / 3 | 22.00 | 10.91 | 12.57 | 40 / 69 | 462.1 | 4 | 18.8% |

The sample profile runs YOLO every third frame and foreground segmentation on every processed frame. It retained all four crossings and ran faster than the every-frame PyTorch variants in this run. The general profile keeps semantic inference on every processed frame. PyTorch is the default because ONNX adds an export and optional dependencies, and the throughput difference came from a single run per variant with some contention.

## Manual count and visual review

I followed the contact area of each visible item across the vertical line at the midpoint of the frame. The bottle moved across around 2.1 s, the can around 4.1 s, the flat cardboard around 6.5 s, and the cup around 8.0 s. A separate box entered from the downstream end and overlapped the cardboard. Its center remained downstream in the inspected sequence around 7.0–8.5 s. The box contributed zero forward crossings.

| Physical item | Demo event time (s) | Track ID | Recorded label | Object speed at event (px/s) |
| --- | ---: | ---: | --- | ---: |
| Transparent bottle | 2.083 | 1 | remote | 274.7 |
| Aluminium can | 4.125 | 12 | object | 265.4 |
| Flat cardboard | 6.625 | 15 | book | 252.9 |
| Paper cup | 8.125 | 24 | cup | 323.1 |

The selected run counted **4 of 4 manual crossings**, with zero count error and no duplicate crossings. The first hybrid run counted the bottle twice after it received overlapping `remote` and `keyboard` detections. Class-agnostic suppression removed the duplicate in the final run. The final bottle track retained its ID while its COCO label changed. Foreground supplied the can crossing that the YOLO-only run missed. The foreground-only run missed the cup crossing. The cup maintained a confirmed ID through the crossing in the hybrid run. The downstream box lacked a persistent separate track during overlap, and some foreground boxes on the can were partial or included adjacent motion. The sample profile excludes the lower-right watermark-like overlay and the stationary rails.

## Belt speed and playback

Surface measurements passed quality checks on **45 of 240 frames**. On those frames, the independent belt estimate ranged from **236.9 to 261.7 px/s**, with a median of **247.0 px/s**. Belt speed was unavailable for the other 195 frames, including initialization. The optical-flow test suite used synthetic surfaces with known stationary, forward and reverse displacements. The source has no verified dimensions or physical speed reference, so the physical accuracy of either speed estimator remains unmeasured.

The demo was produced through the HTTP upload and offline session flow. FFmpeg decoded all 240 H.264/yuv420p frames and reported exactly 10.00 seconds. HTTP video-range requests returned 206, and time-indexed metrics returned a count of 0 at the first frame and 4 at 9 seconds. MJPEG and WebSocket delivered replay video and metrics through Uvicorn. In one 10.14-second replay the worker processed 120 frames and still counted all four crossings. Camera hardware and a real RTSP endpoint were unavailable. The browser automation host was unavailable, so browser-native playback itself was unverified.

`pytest -q` passed 22 tests with one dependency deprecation warning. In the Windows sandbox, the test runner used a workspace-local `--basetemp` because its normal temp directory was inaccessible.


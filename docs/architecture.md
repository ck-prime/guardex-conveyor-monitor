# Architecture

```mermaid
flowchart LR
    A[Video file, webcam or RTSP] --> B[Frame and source timestamp]
    B --> C[Hybrid detection and ByteTrack]
    B --> D[Exposed belt optical flow]
    C --> D
    C --> E[Direction count and per-object velocity]
    D --> F[Frame metrics and overlay]
    E --> F
    F --> G[FFmpeg MP4 and CSV or JSON]
    F --> H[Latest JPEG and WebSocket]
```

The CLI and FastAPI call the same pipeline. OpenCV reports file presentation timestamps. The clock falls back to frame index and source FPS if the presentation timestamp repeats or is invalid. Camera capture timestamps come from a monotonic clock. Offline runs process in frame order. Camera capture runs in a dedicated thread with one latest-frame slot, so consumers can skip stale frames. Unrecorded playback uses the file clock and can skip stale frames. Recording consumes each file frame.

YOLO runs in a cropped rectangle with context for protruding objects, and its coordinates are restored before ROI checks. Class-agnostic suppression removes overlapping alternative semantic labels. The foreground detector combines a rolling MOG2 model with contrast against a robust per-column reference. One detector stream feeds ByteTrack. If the ByteTrack dependency cannot load, the tracker logs the issue and uses IoU, constant-velocity prediction, centroid distance, and Hungarian assignment.

A crossing uses observed positions on both sides of a finite, directional line segment with a hysteresis band. The counted registry persists for the entire session. ByteTrack supplies short occlusion recovery. A new session initializes its own tracker, background, counting history and motion state.

Each session runs in one background worker. The server allows one active worker and reuses the latest JPEG for all viewers. H.264 video is encoded with fast-start metadata and checked for expected frame count and first-frame decodability before publication. Frame metrics use the source clock for motion measurement and a separate output playback clock. Indexed playback lookup supports long recordings without loading the entire JSON export into the browser.


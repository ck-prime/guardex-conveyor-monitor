# Known limitations

- The sample has no physical dimensions or independently measured speed. Its object and belt speeds are reported in processing-image pixels per second.
- Low-texture spans often return unavailable belt speed. Object masks, image edges, and perspective reduce the available feature count. A moving camera violates the fixed-camera assumption.
- YOLO11n may attach plausible-looking but incorrect COCO labels to industrial items. The label is descriptive metadata and counting uses track identity and direction.
- A foreground candidate can fragment or merge with neighboring objects. A fully obscured object may be missed or receive a new track ID. Stationary low-contrast items can eventually blend into the foreground background model.
- The MP4 export is silent. Variable-rate sources preserve measurement timestamps but export one frame per decoded frame at a constant nominal rate. The summary flags observed irregular timestamps. Playback metrics follow the actual encoded frame order.
- Replay drops stale frames when operating without recording. Counts in replay can differ from the frame-preserving offline run. Live recordings encode the processed frames at the camera's reported FPS or 30 FPS if unavailable. They can play faster than elapsed capture time when frames were dropped.
- Camera and RTSP availability depends on the backend machine, permissions, drivers, codec and device. The application binds to loopback in the documented commands.


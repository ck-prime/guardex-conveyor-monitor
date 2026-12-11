import csv
import json
import time

import cv2
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import ROOT, Config, read_config
from app.pipeline import run


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOADS", tmp_path/"uploads")
    monkeypatch.setattr(main, "OUTPUTS", tmp_path/"outputs")
    monkeypatch.setattr(main, "CONFIG", tmp_path/"config/default.json")
    monkeypatch.setattr(main, "SESSIONS", {})
    with TestClient(main.app) as client:
        yield client


def wait_done(client, url):
    limit = time.monotonic()+30
    while time.monotonic() < limit:
        data = client.get(url).json()
        if data["status"] in main.TERMINAL:
            return data
        time.sleep(.05)
    pytest.fail("Session did not terminate")


def test_sample_export(tmp_path):
    source = ROOT/"sample_video.mp4"
    if not source.exists():
        pytest.skip("Sample clip missing")
    cfg = read_config(ROOT/"configs/sample_video.json").model_copy(update={"mode":"foreground"})
    summary = run(source,cfg,tmp_path)
    assert summary["frames"] == 240
    assert summary["playback_fps"] == 24
    metrics = json.loads((tmp_path/"metrics.json").read_text())
    assert [m["frame_id"] for m in metrics] == list(range(240))
    assert metrics[-1]["playback_timestamp"] == pytest.approx(239/24)
    with (tmp_path/"frame_metrics.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 240
    with (tmp_path/"counting_events.csv").open() as file:
        events = list(csv.DictReader(file))
    assert len({e["track_id"] for e in events}) == len(events) == summary["total_count"]
    with (tmp_path/"summary.json").open() as file:
        assert json.load(file)["frames"] == 240
    video = cv2.VideoCapture(str(tmp_path/"annotated.mp4"))
    try:
        assert video.read()[0]
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 240
        assert video.get(cv2.CAP_PROP_FPS) == 24
    finally:
        video.release()


def test_startup_invalid_upload_and_cancellation(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.post("/api/videos/upload", files={"file":("bad.mp4",b"invalid")}).status_code == 422
    assert client.post("/api/videos/upload", files={"file":("bad.txt",b"x")}).status_code == 415
    assert client.post("/api/sessions", json={"kind":"rtsp","url":"file:///video"}).status_code == 422
    source = ROOT/"sample_video.mp4"
    if not source.exists():
        pytest.skip("Sample clip missing")
    with source.open("rb") as handle:
        upload = client.post("/api/videos/upload", files={"file":("sample.mp4",handle)})
    assert upload.status_code == 201
    video_id = upload.json()["video_id"]
    assert {"video_id": video_id, "filename": "sample.mp4", "profile": "sample"} in client.get("/api/videos").json()
    assert client.get(f"/api/videos/{video_id}/preview").headers["content-type"] == "image/jpeg"
    response = client.post("/api/sessions",json={"kind":"replay","video_id":video_id,
                                              "config":Config(mode="foreground").model_dump()})
    data = response.json()
    assert data["status"] == "READY"
    url = "/api/sessions/"+data["session_id"]
    assert client.post(url+"/pause").status_code == 409
    assert client.post(url+"/start").json()["status"] == "RUNNING"
    with client.websocket_connect("/ws/sessions/"+data["session_id"]) as socket:
        assert socket.receive_json()["status"] == "RUNNING"
    assert client.post(url+"/pause").json()["status"] == "PAUSED"
    assert client.post(url+"/resume").json()["status"] == "RUNNING"
    assert client.post(url+"/stop").status_code == 200
    assert wait_done(client,url)["status"] == "STOPPED"
    main.SESSIONS[data["session_id"]].worker.join(5)
    assert not main.SESSIONS[data["session_id"]].worker.is_alive()
    reset = client.post(url+"/reset").json()
    assert reset["status"] == "READY" and reset["session_id"] != data["session_id"]


def test_offline_http_artifacts(client, tmp_path):
    import numpy as np

    path = tmp_path/"short.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12., (320, 180))
    assert writer.isOpened()
    try:
        for i in range(18):
            image = np.full((180,320,3), 120, np.uint8)
            cv2.rectangle(image, (16+10*i,78), (43+10*i,112), (40,90,220), -1)
            writer.write(image)
    finally:
        writer.release()
    with path.open("rb") as file:
        uploaded = client.post("/api/videos/upload", files={"file":("short.avi",file)})
    assert uploaded.status_code == 201
    response = client.post("/api/sessions", json={"kind":"offline","video_id":uploaded.json()["video_id"],
                                                "config":Config(mode="foreground").model_dump()})
    url = "/api/sessions/"+response.json()["session_id"]
    assert client.post(url+"/start").status_code == 200
    result = wait_done(client,url)
    assert result["status"] == "COMPLETED", result
    assert result["summary"]["frames"] == 18
    assert client.get(url+"/metrics", params={"at":0}).json()["frame_id"] == 0
    assert client.get(url+"/metrics", params={"at":1}).json()["frame_id"] == 12
    assert client.get(url+"/video", headers={"Range":"bytes=0-15"}).status_code == 206
    assert len(client.get(url+"/download/metrics.json").json()) == 18


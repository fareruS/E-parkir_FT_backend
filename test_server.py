import json
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

import server

client = TestClient(server.app)


def _sample_jpeg_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["backend"] in ("onnxruntime", "cv2.dnn")
    assert data["model"]
    assert data["cameras_count"] == 6


def test_list_cameras():
    resp = client.get("/api/cameras")
    assert resp.status_code == 200
    ids = [c["id"] for c in resp.json()]
    assert ids == ["wiraraja_02", "unpak_02", "unpak_03", "unpak_04", "wiraraja_09", "wiraraja_04"]


def test_unknown_camera_404():
    resp = client.get("/api/cameras/unknown/detect")
    assert resp.status_code == 404


def test_detect_camera_vps_onnx():
    jpeg = _sample_jpeg_bytes()
    with patch.object(server, "grab_camera_frame", return_value=jpeg) as mock_grab:
        resp = client.get("/api/cameras/unpak_03/detect")
    assert resp.status_code == 200
    data = resp.json()
    assert data["camera_id"] == "unpak_03"
    assert data["source"] == "vps_onnx"
    assert data["fallback_needed"] is False
    assert data["image_b64"]
    assert "counts" in data["info"]
    assert "detections" in data["info"]
    assert "inference_ms" in data["info"]
    assert set(data["timings_ms"].keys()) == {
        "frame_kb",
        "preview_kb",
        "grab_ffmpeg_ms",
        "decode_ms",
        "inference_ms",
        "encode_b64_ms",
        "server_total_ms",
    }
    assert mock_grab.call_count == 1


def test_detect_camera_skip_server_fallback():
    jpeg = _sample_jpeg_bytes()
    with patch.object(server, "grab_camera_frame", return_value=jpeg) as mock_grab:
        resp = client.get("/api/cameras/unpak_03/detect?skip_server=1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["camera_id"] == "unpak_03"
    assert data["source"] == "browser_fallback_needed"
    assert data["fallback_needed"] is True
    assert data["info"] is None
    assert data["image_b64"]
    assert mock_grab.call_count == 1


def test_post_detect():
    jpeg = _sample_jpeg_bytes()
    resp = client.post("/api/detect", files={"file": ("sample.jpg", jpeg, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "vps_onnx"
    assert "counts" in data["info"]
    assert "detections" in data["info"]
    assert "inference_ms" in data["info"]
    assert set(data["timings_ms"].keys()) == {"file_kb", "decode_ms", "inference_ms", "server_total_ms"}


def test_detect_camera_stream():
    jpeg = _sample_jpeg_bytes()
    with patch.object(server, "grab_camera_frame", return_value=jpeg) as mock_grab:
        resp = client.get("/api/cameras/unpak_03/detect-stream")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: step" in body
    assert "event: result" in body
    assert "event: done" in body
    assert body.index("event: result") < body.index("event: done")

    blocks = [b.strip() for b in body.strip().split("\n\n") if b.strip()]
    events = {}
    for blk in blocks:
        lines = blk.splitlines()
        ev = lines[0].split("event:", 1)[1].strip()
        events.setdefault(ev, []).append(json.loads(lines[1].split("data:", 1)[1].strip()))

    res_payload = events["result"][0]
    assert res_payload["camera_id"] == "unpak_03"
    assert res_payload["source"] == "vps_onnx"
    assert "counts" in res_payload["info"]
    assert "image_b64" not in res_payload
    assert res_payload["timings_ms"]["json_ready_ms"] > 0

    done_payload = events["done"][0]
    assert done_payload["camera_id"] == "unpak_03"
    assert done_payload["image_b64"]
    assert done_payload["info"] is None
    assert done_payload["timings_ms"]["preview_kb"] > 0
    assert mock_grab.call_count == 1


def test_preview_compression():
    big_rgb = np.random.randint(0, 255, (1000, 2000, 3), dtype=np.uint8)
    preview = server._make_preview_jpeg(big_rgb)
    decoded = cv2.imdecode(np.frombuffer(preview, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    h, w = decoded.shape[:2]
    assert w == server.PREVIEW_MAX_WIDTH
    assert h == 480


if __name__ == "__main__":
    test_health()
    test_list_cameras()
    test_unknown_camera_404()
    test_detect_camera_vps_onnx()
    test_detect_camera_skip_server_fallback()
    test_post_detect()
    test_detect_camera_stream()
    test_preview_compression()
    print("All poc_cctv/test_server.py checks passed.")

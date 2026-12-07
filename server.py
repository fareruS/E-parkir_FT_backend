from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent

_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


def _resolve_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"{label} not found in: {[str(c) for c in candidates]}")


CAMERAS_PATH = _resolve_existing(
    [
        Path(os.environ["CAMERAS_JSON"]) if "CAMERAS_JSON" in os.environ else Path("__nonexistent__"),
        BASE_DIR / "cameras_v2.json",
        BASE_DIR.parent.parent / "PyImage" / "cameras_v2.json",
    ],
    "cameras_v2.json",
)
CONFIG_PATH = _resolve_existing(
    [
        BASE_DIR / "parkiran_custom.yaml",
        BASE_DIR.parent / "parkiran_custom.yaml",
        BASE_DIR.parent / "YOLO" / "parkiran_custom.yaml",
    ],
    "parkiran_custom.yaml",
)

with CONFIG_PATH.open("r", encoding="utf-8") as _f:
    CONFIG: dict = yaml.safe_load(_f)

_model_rel = Path(CONFIG.get("model_path", "best.onnx"))
MODEL_PATH = _resolve_existing(
    (
        [_model_rel]
        if _model_rel.is_absolute()
        else [
            CONFIG_PATH.parent / _model_rel,
            BASE_DIR / _model_rel,
            BASE_DIR.parent / _model_rel,
            BASE_DIR.parent / "YOLO" / _model_rel,
        ]
    ),
    str(_model_rel),
)

MODEL_NAME: str = str(CONFIG.get("display_name") or CONFIG.get("name") or MODEL_PATH.stem)
CLASSES: list[str] = list(CONFIG["classes"])
CONF_THRES: float = float(CONFIG.get("confidence_threshold", 0.35))
NMS_THRES: float = float(CONFIG.get("nms_threshold", 0.45))
PREVIEW_MAX_WIDTH: int = int(os.environ.get("PREVIEW_MAX_WIDTH", "960"))
PREVIEW_JPEG_QUALITY: int = int(os.environ.get("PREVIEW_JPEG_QUALITY", "72"))
INPUT_SIZE = 640

_net_lock = threading.Lock()
try:
    import onnxruntime as ort

    _opts = ort.SessionOptions()
    _opts.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "2"))
    _opts.inter_op_num_threads = 1
    _session = ort.InferenceSession(str(MODEL_PATH), sess_options=_opts, providers=["CPUExecutionProvider"])
    _input_meta = _session.get_inputs()[0]
    _input_name = _input_meta.name
    if len(_input_meta.shape) == 4 and isinstance(_input_meta.shape[2], int):
        INPUT_SIZE = _input_meta.shape[2]
    _net = None
    BACKEND = "onnxruntime"
except ImportError:
    # shortcut: cv2.dnn fallback when onnxruntime is not installed locally, install onnxruntime on VPS
    _session = None
    _input_name = ""
    _net = cv2.dnn.readNetFromONNX(str(MODEL_PATH))
    BACKEND = "cv2.dnn"


def load_cameras() -> dict[str, dict]:
    raw = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    return {cam["name"]: cam for cam in raw.get("cameras", []) if cam.get("name") and cam.get("url")}


CAMERAS: dict[str, dict] = load_cameras()


def _forward(blob: np.ndarray) -> np.ndarray:
    if _session is not None:
        return _session.run(None, {_input_name: blob})[0]
    with _net_lock:
        _net.setInput(blob)
        return _net.forward()


def _decode_image_bytes(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("Empty image payload.")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid or unsupported image data.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _make_preview_jpeg(image_rgb: np.ndarray) -> bytes:
    """Resize large frames for fast network transfer while preserving full-res detection."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if w > PREVIEW_MAX_WIDTH:
        new_h = max(1, int(round(h * (PREVIEW_MAX_WIDTH / w))))
        bgr = cv2.resize(bgr, (PREVIEW_MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Failed to encode preview JPEG.")
    return buf.tobytes()


def detect_image(image_rgb: np.ndarray) -> dict:
    """Run YOLO11 ONNX detection on an RGB image and return structured detection info."""
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
        raise ValueError("A non-empty image array is required.")

    t0 = time.perf_counter()
    if image_rgb.ndim == 2:
        rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    elif image_rgb.shape[2] == 4:
        rgb = image_rgb[:, :, :3]
    else:
        rgb = image_rgb

    orig_h, orig_w = rgb.shape[:2]
    scale = min(INPUT_SIZE / orig_h, INPUT_SIZE / orig_w)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w, pad_h = (INPUT_SIZE - new_w) / 2, (INPUT_SIZE - new_h) / 2
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1))[None].astype(np.float32) / 255.0
    preds = _forward(blob)[0].T  # (8400, 4 + num_classes)

    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(scores)), class_ids]
    mask = confs >= CONF_THRES

    detections: list[dict] = []
    if mask.any():
        filt_boxes = preds[mask, :4]
        filt_confs = confs[mask]
        filt_cids = class_ids[mask]

        x1 = np.clip((filt_boxes[:, 0] - filt_boxes[:, 2] / 2 - left) / scale, 0, orig_w)
        y1 = np.clip((filt_boxes[:, 1] - filt_boxes[:, 3] / 2 - top) / scale, 0, orig_h)
        x2 = np.clip((filt_boxes[:, 0] + filt_boxes[:, 2] / 2 - left) / scale, 0, orig_w)
        y2 = np.clip((filt_boxes[:, 1] + filt_boxes[:, 3] / 2 - top) / scale, 0, orig_h)
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

        kept: list[int] = []
        for cid in np.unique(filt_cids):
            cls_mask = np.where(filt_cids == cid)[0]
            indices = cv2.dnn.NMSBoxes(
                xywh[cls_mask].tolist(), filt_confs[cls_mask].tolist(), CONF_THRES, NMS_THRES
            )
            if len(indices) > 0:
                kept.extend(cls_mask[np.array(indices).flatten()].tolist())

        kept.sort(key=lambda idx: float(filt_confs[idx]), reverse=True)
        for idx in kept:
            cid = int(filt_cids[idx])
            conf = float(filt_confs[idx])
            label = CLASSES[cid] if cid < len(CLASSES) else str(cid)
            detections.append(
                {
                    "class": label,
                    "class_id": cid,
                    "confidence": round(conf, 4),
                    "bbox": [
                        round(float(x1[idx]), 1),
                        round(float(y1[idx]), 1),
                        round(float(x2[idx]), 1),
                        round(float(y2[idx]), 1),
                    ],
                }
            )

    counts = {cls: sum(1 for d in detections if d["class"] == cls) for cls in CLASSES}
    return {
        "model": MODEL_NAME,
        "image_size": {"width": orig_w, "height": orig_h},
        "counts": counts,
        "total": len(detections),
        "detections": detections,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def grab_camera_frame(camera: dict, timeout: float = 20.0) -> bytes:
    """Grab 1 JPEG frame from an HLS (.m3u8) camera stream on demand."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
    if camera.get("insecure"):
        cmd.extend(["-tls_verify", "0"])
    cmd.extend(
        [
            "-rw_timeout",
            str(int(timeout * 1_000_000)),
            "-i",
            camera["url"],
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err or 'unknown error'}")

    data = proc.stdout
    start = data.find(_JPEG_SOI)
    end = data.find(_JPEG_EOI, start + 2) if start != -1 else -1
    if start == -1 or end == -1:
        raise RuntimeError("ffmpeg did not output a valid JPEG frame.")
    return data[start : end + 2]


app = FastAPI(title="ParkEye CCTV VPS Inference API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/best.onnx")
def serve_model():
    return FileResponse(MODEL_PATH, media_type="application/octet-stream")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "backend": BACKEND,
        "model": MODEL_NAME,
        "cameras_count": len(CAMERAS),
    }


@app.get("/api/cameras")
def list_cameras():
    return [
        {"id": cam_id, "insecure": bool(cam.get("insecure", False))}
        for cam_id, cam in CAMERAS.items()
    ]


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.get("/api/cameras/{camera_id}/detect")
def detect_camera(camera_id: str, skip_server: bool = False):
    camera = CAMERAS.get(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")

    t_start = time.perf_counter()
    try:
        t0 = time.perf_counter()
        jpeg_bytes = grab_camera_frame(camera)
        grab_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to grab frame: {exc}") from exc

    frame_kb = round(len(jpeg_bytes) / 1024.0, 1)
    timings = {
        "frame_kb": frame_kb,
        "preview_kb": frame_kb,
        "grab_ffmpeg_ms": grab_ms,
        "decode_ms": 0.0,
        "inference_ms": 0.0,
        "encode_b64_ms": 0.0,
        "server_total_ms": 0.0,
    }

    try:
        t2 = time.perf_counter()
        image_rgb = _decode_image_bytes(jpeg_bytes)
        timings["decode_ms"] = round((time.perf_counter() - t2) * 1000.0, 1)

        t1 = time.perf_counter()
        preview_bytes = _make_preview_jpeg(image_rgb)
        image_b64 = base64.b64encode(preview_bytes).decode("ascii")
        timings["encode_b64_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
        timings["preview_kb"] = round(len(preview_bytes) / 1024.0, 1)
    except Exception as exc:
        image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "camera_id": camera_id,
            "source": "browser_fallback_needed",
            "fallback_needed": True,
            "server_error": str(exc),
            "image_b64": image_b64,
            "info": None,
            "timings_ms": timings,
        }

    if skip_server:
        timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "camera_id": camera_id,
            "source": "browser_fallback_needed",
            "fallback_needed": True,
            "image_b64": image_b64,
            "info": None,
            "timings_ms": timings,
        }

    try:
        info = detect_image(image_rgb)
        timings["inference_ms"] = info["inference_ms"]
        timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "camera_id": camera_id,
            "source": "vps_onnx",
            "fallback_needed": False,
            "image_b64": image_b64,
            "info": info,
            "timings_ms": timings,
        }
    except Exception as exc:
        timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "camera_id": camera_id,
            "source": "browser_fallback_needed",
            "fallback_needed": True,
            "server_error": str(exc),
            "image_b64": image_b64,
            "info": None,
            "timings_ms": timings,
        }


@app.get("/api/cameras/{camera_id}/detect-stream")
def detect_camera_stream(camera_id: str, skip_server: bool = False):
    camera = CAMERAS.get(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")

    def gen():
        t_start = time.perf_counter()
        tls_note = " (tls_verify=0)" if camera.get("insecure") else ""
        yield _sse("step", {"stage": "ffmpeg_start", "msg": f"[1/4] Membuka HLS stream {camera_id} via ffmpeg{tls_note}..."})
        try:
            t0 = time.perf_counter()
            jpeg_bytes = grab_camera_frame(camera)
            grab_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as exc:
            err_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse("fail", {"detail": f"Failed to grab frame ({err_ms} ms): {exc}"})
            return

        frame_kb = round(len(jpeg_bytes) / 1024.0, 1)
        timings = {
            "frame_kb": frame_kb,
            "preview_kb": frame_kb,
            "grab_ffmpeg_ms": grab_ms,
            "decode_ms": 0.0,
            "inference_ms": 0.0,
            "json_ready_ms": 0.0,
            "encode_b64_ms": 0.0,
            "server_total_ms": 0.0,
        }
        yield _sse("step", {"stage": "ffmpeg_done", "msg": f"[2/4] Frame diterima ({frame_kb} KB) dalam {grab_ms} ms. Decode JPEG..."})

        try:
            t2 = time.perf_counter()
            image_rgb = _decode_image_bytes(jpeg_bytes)
            timings["decode_ms"] = round((time.perf_counter() - t2) * 1000.0, 1)
        except Exception as exc:
            image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse("step", {"stage": "decode_error", "msg": f"[3/4] Decode gagal ({exc}), kirim mentah ke browser..."})
            yield _sse(
                "done",
                {
                    "camera_id": camera_id,
                    "source": "browser_fallback_needed",
                    "fallback_needed": True,
                    "server_error": str(exc),
                    "image_b64": image_b64,
                    "info": None,
                    "timings_ms": timings,
                },
            )
            return

        if skip_server:
            t1 = time.perf_counter()
            preview_bytes = _make_preview_jpeg(image_rgb)
            image_b64 = base64.b64encode(preview_bytes).decode("ascii")
            timings["encode_b64_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
            timings["preview_kb"] = round(len(preview_bytes) / 1024.0, 1)
            timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse("step", {"stage": "skip_server", "msg": f"[3/4] Kompres {frame_kb} -> {timings['preview_kb']} KB. Server inference dilewati (skip_server=1)..."})
            yield _sse(
                "done",
                {
                    "camera_id": camera_id,
                    "source": "browser_fallback_needed",
                    "fallback_needed": True,
                    "image_b64": image_b64,
                    "info": None,
                    "timings_ms": timings,
                },
            )
            return

        yield _sse("step", {"stage": "onnx_start", "msg": f"[3/4] Decode {timings['decode_ms']} ms. Jalankan {MODEL_NAME} ({BACKEND})..."})
        try:
            info = detect_image(image_rgb)
            timings["inference_ms"] = info["inference_ms"]
            timings["json_ready_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse(
                "result",
                {
                    "camera_id": camera_id,
                    "source": "vps_onnx",
                    "fallback_needed": False,
                    "info": info,
                    "timings_ms": dict(timings),
                },
            )
            t1 = time.perf_counter()
            preview_bytes = _make_preview_jpeg(image_rgb)
            image_b64 = base64.b64encode(preview_bytes).decode("ascii")
            timings["encode_b64_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
            timings["preview_kb"] = round(len(preview_bytes) / 1024.0, 1)
            timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse(
                "step",
                {
                    "stage": "onnx_done",
                    "msg": (
                        f"[4/4] JSON terkirim ({timings['json_ready_ms']} ms). Kompres preview "
                        f"{frame_kb} -> {timings['preview_kb']} KB ({timings['encode_b64_ms']} ms), kirim gambar..."
                    ),
                },
            )
            yield _sse(
                "done",
                {
                    "camera_id": camera_id,
                    "source": "vps_onnx",
                    "fallback_needed": False,
                    "image_b64": image_b64,
                    "info": None,
                    "timings_ms": timings,
                },
            )
        except Exception as exc:
            t1 = time.perf_counter()
            preview_bytes = _make_preview_jpeg(image_rgb)
            image_b64 = base64.b64encode(preview_bytes).decode("ascii")
            timings["encode_b64_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
            timings["preview_kb"] = round(len(preview_bytes) / 1024.0, 1)
            timings["server_total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse("step", {"stage": "onnx_error", "msg": f"[3/4] Server inference gagal ({exc}), pindah ke fallback browser..."})
            yield _sse(
                "done",
                {
                    "camera_id": camera_id,
                    "source": "browser_fallback_needed",
                    "fallback_needed": True,
                    "server_error": str(exc),
                    "image_b64": image_b64,
                    "info": None,
                    "timings_ms": timings,
                },
            )

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/detect")
async def detect_upload(file: UploadFile = File(...)):
    t_start = time.perf_counter()
    data = await file.read()
    t_dec = time.perf_counter()
    try:
        image_rgb = _decode_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    decode_ms = round((time.perf_counter() - t_dec) * 1000.0, 1)
    info = detect_image(image_rgb)
    return {
        "source": "vps_onnx",
        "info": info,
        "timings_ms": {
            "file_kb": round(len(data) / 1024.0, 1),
            "decode_ms": decode_ms,
            "inference_ms": info["inference_ms"],
            "server_total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        },
    }

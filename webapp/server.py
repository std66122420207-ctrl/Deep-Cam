"""FastAPI server for Deep-Live-Cam Web.

Endpoints
---------
GET    /                     Thai single-page app
GET    /api/info             engine status, source face, presets, samples, phone URL + QR
POST   /api/source           multipart upload (or camera snapshot) -> source face
POST   /api/source/sample    {"id": "face_a"} -> use a bundled sample face
DELETE /api/source           clear the source face (preview becomes a plain mirror)
GET    /api/cameras          list server-side cameras (index, resolution)
WS     /ws/swap              browser camera:  send JPEG frame(s) -> receive swapped JPEG packets
WS     /ws/webcam            server camera:  start/config/pause/stop -> receive swapped JPEG packets

Wire protocol (server -> client, both websockets)
    binary : [4-byte big-endian meta length][meta JSON (utf-8)][JPEG bytes]
    text   : JSON events (hello/started/config/paused/stopped/error/pong)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

WEBAPP_DIR = os.path.dirname(os.path.abspath(__file__))
if WEBAPP_DIR not in sys.path:
    sys.path.insert(0, WEBAPP_DIR)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import engine as eng  # noqa: E402
from engine import EngineError, FaceSwapEngine, ProcessOptions, pack_packet  # noqa: E402

STATIC_DIR = os.path.join(WEBAPP_DIR, "static")


class RevalidatedStaticFiles(StaticFiles):
    """UI assets: always revalidate (ETag -> cheap 304) so a browser never
    keeps running an old app.js/style.css against a new index.html."""

    def file_response(self, *args: Any, **kwargs: Any):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_FRAME_BYTES = 4 * 1024 * 1024

# --------------------------------------------------------------------------
# Presets: power / smoothness profiles sent to the browser and to the engine
# --------------------------------------------------------------------------
PRESETS: Dict[str, Dict[str, Any]] = {
    "auto": {
        "label": "อัตโนมัติ",
        "hint": "30 fps · 640p · ปรับตามอุปกรณ์",
        "fps": 30, "width": 640, "quality": 65,
        "detect_interval": 0, "detect_period_ms": 0, "swap_fps": 0.0, "idle_skip": True,
    },
    "eco": {
        "label": "ประหยัดไฟ",
        "hint": "15 fps · 448p · รีเฟรชหน้า ~2.5/วิ",
        "fps": 15, "width": 448, "quality": 50,
        "detect_interval": 3, "detect_period_ms": 900, "swap_fps": 2.5, "idle_skip": True,
    },
    "balanced": {
        "label": "สมดุล",
        "hint": "24 fps · 640p · รีเฟรชหน้า ~4/วิ",
        "fps": 24, "width": 640, "quality": 62,
        "detect_interval": 2, "detect_period_ms": 600, "swap_fps": 4.0, "idle_skip": True,
    },
    "smooth": {
        "label": "ลื่นสุด",
        "hint": "30 fps · 640p · คุณภาพสูง",
        "fps": 30, "width": 640, "quality": 72,
        "detect_interval": 1, "detect_period_ms": 300, "swap_fps": 0.0, "idle_skip": True,
    },
    # High-refresh preset for strong machines (NVIDIA CUDA/TensorRT + a
    # 60/120 fps camera + 120 Hz display). The engine switches itself to the
    # async worker when a synchronous swap cannot fit the 8.3 ms frame
    # budget, so on slower devices it degrades instead of stalling.
    "ultra": {
        "label": "120 fps",
        "hint": "120 fps · 640p · ต้องใช้ GPU แรง + กล้อง/จอ 120 Hz",
        "fps": 120, "width": 640, "quality": 60,
        "detect_interval": 2, "detect_period_ms": 200, "swap_fps": 0.0, "idle_skip": True,
    },
}


def preset_public() -> Dict[str, Dict[str, Any]]:
    return {k: dict(v, id=k) for k, v in PRESETS.items()}


def preset_options(preset_id: str) -> ProcessOptions:
    p = PRESETS.get(preset_id) or PRESETS["auto"]
    return ProcessOptions(
        quality=p["quality"],
        detect_interval=p["detect_interval"],
        idle_skip=p["idle_skip"],
        detect_period_ms=p["detect_period_ms"],
        swap_fps=p["swap_fps"],
        target_fps=float(p["fps"]),
    )


def _clean_preset(value: Any) -> str:
    return value if isinstance(value, str) and value in PRESETS else "auto"


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------
def load_samples() -> List[Dict[str, str]]:
    sdir = eng.SAMPLES_DIR
    meta_path = os.path.join(sdir, "samples.json")
    out: List[Dict[str, str]] = []
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            items = json.load(fh)
    except Exception:
        items = []
    for it in items:
        try:
            sid = str(it["id"])
            f = str(it["file"])
            th = str(it.get("thumb") or f)
            if "/" in f or "\\" in f or ".." in f or "/" in th or "\\" in th or ".." in th:
                continue
            if not os.path.isfile(os.path.join(sdir, f)):
                continue
            out.append({
                "id": sid,
                "name": str(it.get("name") or sid),
                "url": "/samples/" + f,
                "thumb": "/samples/" + th,
            })
        except Exception:
            continue
    return out


# --------------------------------------------------------------------------
# Server-side camera capture (DirectShow MJPG on Windows, latest-frame-only)
# --------------------------------------------------------------------------
class CameraError(RuntimeError):
    pass


class FrameSource:
    width: int = 0
    height: int = 0
    name: str = "camera"

    # Producers call _publish() after storing a frame. Waiting on this
    # condition in a worker thread wakes within ~0.1 ms; asyncio.sleep on
    # Windows rounds every wait up to the ~15.6 ms system timer, which capped
    # the server-camera stream at ~64-80 fps.
    _frame_cv: Optional[threading.Condition] = None

    def latest(self, after_seq: int) -> Optional[Tuple[int, np.ndarray]]:  # pragma: no cover
        raise NotImplementedError

    def _publish(self) -> None:
        cv = self._frame_cv
        if cv is not None:
            with cv:
                cv.notify_all()

    def wait_latest(self, after_seq: int, timeout: float) -> Optional[Tuple[int, np.ndarray]]:
        """Block (in a worker thread) until a frame newer than ``after_seq``
        exists or ``timeout`` seconds pass."""
        got = self.latest(after_seq)
        if got is not None:
            return got
        cv = self._frame_cv
        if cv is None:
            time.sleep(min(timeout, 0.002))
            return self.latest(after_seq)
        with cv:
            cv.wait_for(lambda: self.latest(after_seq) is not None, timeout)
        return self.latest(after_seq)

    def set_paused(self, paused: bool) -> None:
        pass

    def close(self) -> None:
        pass


class ServerCamera(FrameSource):
    """Capture thread keeps only the newest frame (never queues). When paused
    it blocks on an event and stops reading from the device to save power."""

    def __init__(self, index: int, width: int = 640, height: int = 480, fps: float = 30.0):
        self.index = int(index)
        self.requested = (int(width), int(height))
        self.requested_fps = float(max(1.0, fps))
        self.cap, self.width, self.height = self._open(self.index, *self.requested, fps=self.requested_fps)
        self.fps = 0.0
        with contextlib.suppress(Exception):
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.name = f"กล้อง #{self.index}"
        self._lock = threading.Lock()
        self._frame_cv = threading.Condition()
        self._seq = 0
        self._latest: Optional[Tuple[int, np.ndarray]] = None
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._fails = 0
        self.error: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.index}", daemon=True)
        self._thread.start()

    @staticmethod
    def _open(index: int, width: int, height: int, fps: float = 30.0):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(index, be)
                if not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    continue
                if sys.platform == "win32" and be == cv2.CAP_DSHOW:
                    # MJPG avoids USB bandwidth limits at 720p+ (same as
                    # Deep-Live-Cam's modules/video_capture.py).
                    with contextlib.suppress(Exception):
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                with contextlib.suppress(Exception):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    cap.set(cv2.CAP_PROP_FPS, float(fps))
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                frame = None
                ok = False
                for _ in range(8):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        break
                    time.sleep(0.05)
                if ok and frame is not None:
                    return cap, int(frame.shape[1]), int(frame.shape[0])
                cap.release()
            except Exception:
                if cap is not None:
                    with contextlib.suppress(Exception):
                        cap.release()
        raise CameraError(
            f"เปิดกล้อง #{index} ไม่สำเร็จ – ตรวจสอบว่ากล้องไม่ได้ถูกใช้โดยแอปอื่น "
            "หรือติดตั้ง Iriun Webcam แล้วหรือยัง"
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._resume.is_set():
                self._resume.wait(0.2)
                continue
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self._fails += 1
                if self._fails > 80:
                    self.error = "กล้องหยุดส่งภาพ (อาจถูกถอดออกหรือถูกแอปอื่นแย่งใช้)"
                time.sleep(0.01)
                continue
            self._fails = 0
            self.error = None
            with self._lock:
                self._seq += 1
                self._latest = (self._seq, frame)
            self._publish()

    def latest(self, after_seq: int) -> Optional[Tuple[int, np.ndarray]]:
        with self._lock:
            if self._latest is None or self._latest[0] <= after_seq:
                return None
            return self._latest

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._resume.clear()
        else:
            self._resume.set()

    def close(self) -> None:
        self._stop.set()
        self._resume.set()
        with contextlib.suppress(Exception):
            self._thread.join(timeout=1.0)
        with contextlib.suppress(Exception):
            self.cap.release()


class FakeCamera(FrameSource):
    """Test/dev helper: DLC_WEB_FAKE_CAM=/path/to/image.jpg (or a video file /
    folder of images) lets /ws/webcam run without a physical camera."""

    def __init__(self, path: str, fps: float = 30.0):
        self.path = path
        self.name = "fake camera"
        self._frames: List[np.ndarray] = []
        if os.path.isdir(path):
            for fn in sorted(os.listdir(path)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    img = cv2.imread(os.path.join(path, fn))
                    if img is not None:
                        self._frames.append(img)
        elif os.path.isfile(path):
            img = cv2.imread(path)
            if img is not None:
                self._frames.append(img)
            else:
                cap = cv2.VideoCapture(path)
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    self._frames.append(fr)
                    if len(self._frames) >= 120:
                        break
                cap.release()
        if not self._frames:
            raise CameraError("ไม่พบไฟล์ภาพสำหรับ fake camera: " + path)
        self.height, self.width = self._frames[0].shape[:2]
        self._lock = threading.Lock()
        self._frame_cv = threading.Condition()
        self._seq = 0
        self._latest: Optional[Tuple[int, np.ndarray]] = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._interval = 1.0 / max(1.0, fps)
        self.error: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, name="cam-fake", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        i = 0
        while not self._stop.is_set():
            time.sleep(self._interval)
            if self._paused.is_set():
                continue
            fr = self._frames[i % len(self._frames)]
            i += 1
            with self._lock:
                self._seq += 1
                self._latest = (self._seq, fr)
            self._publish()

    def latest(self, after_seq: int) -> Optional[Tuple[int, np.ndarray]]:
        with self._lock:
            if self._latest is None or self._latest[0] <= after_seq:
                return None
            return self._latest

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):
            self._thread.join(timeout=1.0)


def open_camera_source(index: int, width: int = 640, height: int = 480, fps: float = 30.0) -> FrameSource:
    fake = os.environ.get("DLC_WEB_FAKE_CAM")
    if fake:
        return FakeCamera(fake, fps=fps)
    return ServerCamera(index, width, height, fps=fps)


_cam_probe_lock = threading.Lock()
_cam_probe_cache: Dict[str, Any] = {"ts": 0.0, "items": []}


def probe_cameras(force: bool = False) -> List[Dict[str, Any]]:
    with _cam_probe_lock:
        now = time.time()
        if not force and now - _cam_probe_cache["ts"] < 10.0:
            return list(_cam_probe_cache["items"])
        items: List[Dict[str, Any]] = []
        fake = os.environ.get("DLC_WEB_FAKE_CAM")
        if fake:
            try:
                src = FakeCamera(fake)
                items.append({"index": 0, "name": "Fake camera (dev)", "width": src.width, "height": src.height, "ok": True})
                src.close()
            except Exception:
                pass
            _cam_probe_cache.update(ts=now, items=items)
            return list(items)
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for idx in range(4):
            name = f"กล้อง #{idx}"
            for be in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, be)
                    if not cap.isOpened():
                        if cap is not None:
                            cap.release()
                        continue
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    ok, _fr = cap.read()
                    cap.release()
                    if ok:
                        items.append({"index": idx, "name": name, "width": w, "height": h, "ok": True})
                        break
                except Exception:
                    if cap is not None:
                        with contextlib.suppress(Exception):
                            cap.release()
        _cam_probe_cache.update(ts=now, items=items)
        return list(items)


# --------------------------------------------------------------------------
# App context / factory
# --------------------------------------------------------------------------
@dataclass
class WebSettings:
    port: int = 8000
    https_port: int = 8443
    https: bool = True
    threads: int = 4
    det_size: int = 320
    provider: str = "auto"
    swap_mode: str = "auto"


class AppContext:
    def __init__(self, engine: FaceSwapEngine, settings: WebSettings):
        self.engine = engine
        self.settings = settings
        self.urls: Dict[str, Optional[str]] = {}
        self.phone_url: str = ""
        self.qr_svg: str = ""

    def info(self) -> Dict[str, Any]:
        e = self.engine
        info = e.info()
        info["source"] = e.source_info()
        info["presets"] = preset_public()
        info["preset_order"] = list(PRESETS.keys())
        info["samples"] = load_samples()
        info["urls"] = dict(self.urls)
        info["phone_url"] = self.phone_url
        info["qr_svg"] = self.qr_svg
        info["https"] = bool(self.settings.https)
        info["version"] = "1.0"
        info["limits"] = {
            "swap_threshold_ms": eng.ASYNC_SWAP_THRESHOLD_MS,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        }
        return info


def _json_error(message: str, status: int = 400, code: str = "error") -> JSONResponse:
    return JSONResponse({"ok": False, "error": message, "code": code}, status_code=status)


def create_app(engine: FaceSwapEngine, settings: Optional[WebSettings] = None) -> FastAPI:
    settings = settings or WebSettings()
    ctx = AppContext(engine, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load models in a background thread so the page and /api/info are
        # available immediately (the UI shows a "loading models" state).
        if not engine.ready and not engine.loading:
            threading.Thread(target=engine.load, name="dlc-web-load", daemon=True).start()
        yield

    app = FastAPI(title="Deep-Live-Cam Web", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.ctx = ctx

    # Optional secret-link gate (env DLC_ACCESS_KEY): required before exposing
    # the app to the internet, e.g. through a Cloudflare Tunnel.
    import auth  # noqa: E402  (same folder as engine.py)
    _key = auth.resolve_key(engine.data_dir)
    if _key:
        app.add_middleware(auth.AccessKeyGate, key=_key)
    app.state.access_key = _key

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", RevalidatedStaticFiles(directory=STATIC_DIR), name="static")
    if os.path.isdir(eng.SAMPLES_DIR):
        app.mount("/samples", StaticFiles(directory=eng.SAMPLES_DIR), name="samples")

    @app.get("/")
    async def index():
        path = os.path.join(STATIC_DIR, "index.html")
        if not os.path.isfile(path):
            return JSONResponse({"error": "static/index.html missing"}, status_code=500)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico")
    async def favicon():
        path = os.path.join(STATIC_DIR, "favicon.svg")
        if os.path.isfile(path):
            return FileResponse(path, media_type="image/svg+xml")
        return JSONResponse({}, status_code=404)

    @app.get("/api/info")
    async def api_info():
        return await run_in_threadpool(ctx.info)

    @app.post("/api/source")
    async def api_source_upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            return _json_error("ไฟล์ใหญ่เกินไป (สูงสุด 12 MB)", 413)
        if not data:
            return _json_error("ไม่พบไฟล์รูปภาพ", 400)
        if not engine.ready:
            return _json_error("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", 503, "loading")
        label = os.path.basename(file.filename or "อัปโหลด")[:80]
        try:
            src = await run_in_threadpool(engine.set_source_from_bytes, data, label, True)
        except EngineError as exc:
            return _json_error(str(exc), 400, "source")
        except Exception as exc:  # noqa: BLE001
            return _json_error(f"ตั้งต้นใบหน้าไม่สำเร็จ: {exc}", 500, "source")
        return {"ok": True, "source": src, "info": await run_in_threadpool(ctx.info)}

    @app.post("/api/source/sample")
    async def api_source_sample(payload: Dict[str, Any]):
        sid = str(payload.get("id") or "")
        item = next((s for s in load_samples() if s["id"] == sid), None)
        if item is None:
            return _json_error("ไม่พบตัวอย่างใบหน้าที่เลือก", 404)
        if not engine.ready:
            return _json_error("โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่", 503, "loading")
        path = os.path.join(eng.SAMPLES_DIR, os.path.basename(item["url"]))
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            src = await run_in_threadpool(engine.set_source_from_bytes, data, item["name"], True)
        except EngineError as exc:
            return _json_error(str(exc), 400, "source")
        except Exception as exc:  # noqa: BLE001
            return _json_error(f"ตั้งต้นใบหน้าไม่สำเร็จ: {exc}", 500, "source")
        return {"ok": True, "source": src, "info": await run_in_threadpool(ctx.info)}

    @app.delete("/api/source")
    async def api_source_clear():
        await run_in_threadpool(engine.clear_source)
        return {"ok": True, "source": None, "info": await run_in_threadpool(ctx.info)}

    @app.get("/api/cameras")
    async def api_cameras(refresh: int = 0):
        items = await run_in_threadpool(probe_cameras, bool(refresh))
        return {"ok": True, "cameras": items}

    # ---------------------------------------------------------- WS: browser
    @app.websocket("/ws/swap")
    async def ws_swap(ws: WebSocket):
        await ws.accept()
        state = {"preset": "auto", "busy": 0}

        async def send_json(obj: Dict[str, Any]) -> None:
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps(obj, ensure_ascii=False))

        await send_json({"type": "hello", "mode": "browser", "preset": state["preset"],
                         "ready": engine.ready, "mode_engine": engine.info().get("mode")})
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                text = msg.get("text")
                if data is not None:
                    if not data or len(data) > MAX_FRAME_BYTES:
                        continue
                    if not engine.ready:
                        await send_json({"type": "error", "code": "loading",
                                         "message": "โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่"})
                        continue
                    arr = np.frombuffer(data, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        await send_json({"type": "error", "code": "frame", "message": "อ่านเฟรมภาพไม่ได้"})
                        continue
                    try:
                        jpeg, meta = await run_in_threadpool(engine.process, frame, preset_options(state["preset"]))
                    except EngineError as exc:
                        await send_json({"type": "error", "code": "engine", "message": str(exc)})
                        continue
                    except Exception as exc:  # noqa: BLE001
                        await send_json({"type": "error", "code": "engine", "message": f"ประมวลผลไม่สำเร็จ: {exc}"})
                        continue
                    meta["preset"] = state["preset"]
                    await ws.send_bytes(pack_packet(meta, jpeg))
                elif text is not None:
                    try:
                        cmd = json.loads(text)
                    except Exception:
                        continue
                    ctype = cmd.get("type")
                    if ctype == "ping":
                        await send_json({"type": "pong", "t": cmd.get("t"), "now": time.time()})
                    elif ctype == "config":
                        state["preset"] = _clean_preset(cmd.get("preset"))
                        await send_json({"type": "config", "preset": state["preset"]})
                    elif ctype == "pause":
                        await send_json({"type": "paused", "paused": bool(cmd.get("paused", True))})
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001
            print(f"[ws/swap] closed: {exc}", flush=True)

    # ---------------------------------------------------------- WS: webcam
    @app.websocket("/ws/webcam")
    async def ws_webcam(ws: WebSocket):
        await ws.accept()
        send_lock = asyncio.Lock()

        async def send_json(obj: Dict[str, Any]) -> None:
            async with send_lock:
                with contextlib.suppress(Exception):
                    await ws.send_text(json.dumps(obj, ensure_ascii=False))

        async def send_bytes(payload: bytes) -> None:
            async with send_lock:
                await ws.send_bytes(payload)

        state: Dict[str, Any] = {
            "preset": "auto",
            "paused": False,
            "source": None,      # FrameSource
            "task": None,        # asyncio.Task running sender()
            "generation": 0,
        }

        async def stop_pipeline() -> None:
            state["generation"] += 1
            task = state["task"]
            state["task"] = None
            if task is not None and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            src = state["source"]
            state["source"] = None
            if src is not None:
                with contextlib.suppress(Exception):
                    await run_in_threadpool(src.close)

        async def sender(gen: int, src: FrameSource, camera_index: int) -> None:
            last_seq = -1
            next_t = time.perf_counter()
            err_sent = 0
            try:
                while gen == state["generation"]:
                    if state["paused"]:
                        await asyncio.sleep(0.02)
                        next_t = time.perf_counter()
                        continue
                    got = src.latest(last_seq)
                    if got is None:
                        now = time.perf_counter()
                        if now - next_t > 1.0:
                            next_t = now
                        # Wake on the camera's next frame (thread wait, see
                        # FrameSource._frame_cv) instead of polling.
                        await run_in_threadpool(src.wait_latest, last_seq, 0.05)
                        continue
                    last_seq, raw = got
                    if not engine.ready:
                        await send_json({"type": "error", "code": "loading",
                                         "message": "โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่"})
                        await asyncio.sleep(0.25)
                        continue
                    preset_id = state["preset"]
                    p = PRESETS[preset_id]
                    frame = raw.copy()
                    fw = frame.shape[1]
                    if fw > p["width"]:
                        nh = max(2, int(round(frame.shape[0] * p["width"] / fw / 2.0)) * 2)
                        frame = await run_in_threadpool(
                            cv2.resize, frame, (int(p["width"]), nh), interpolation=cv2.INTER_AREA
                        )
                    try:
                        jpeg, meta = await run_in_threadpool(engine.process, frame, preset_options(preset_id))
                    except Exception as exc:  # noqa: BLE001
                        err_sent += 1
                        if err_sent <= 3 or err_sent % 50 == 0:
                            await send_json({"type": "error", "code": "engine", "message": f"ประมวลผลไม่สำเร็จ: {exc}"})
                        await asyncio.sleep(0.1)
                        continue
                    err_sent = 0
                    meta["preset"] = preset_id
                    meta["camera"] = camera_index
                    if src.error:
                        meta["camera_error"] = src.error
                    await send_bytes(pack_packet(meta, jpeg))
                    # Frame pacing with drop, never queue: if we are behind,
                    # restart the clock at "now" instead of catching up.
                    next_t += 1.0 / max(1, int(p["fps"]))
                    now = time.perf_counter()
                    if next_t < now:
                        next_t = now
                    elif next_t - now < 0.03:
                        # Short waits: precise thread sleep (asyncio.sleep
                        # on Windows would stretch an 8 ms wait to ~15.6 ms).
                        await run_in_threadpool(time.sleep, next_t - now)
                    else:
                        await asyncio.sleep(next_t - now)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[ws/webcam] sender ended: {exc}", flush=True)
                await send_json({"type": "error", "code": "ws", "message": "การส่งภาพหยุดลง กรุณากดเริ่มอีกครั้ง"})

        try:
            e_info = engine.info()
            await send_json({
                "type": "hello", "mode": "webcam", "preset": state["preset"],
                "ready": engine.ready, "mode_engine": e_info.get("mode"),
            })
            while True:
                raw_msg = await ws.receive_text()
                try:
                    cmd = json.loads(raw_msg)
                except Exception:
                    continue
                ctype = cmd.get("type")
                if ctype == "ping":
                    await send_json({"type": "pong", "t": cmd.get("t"), "now": time.time()})
                elif ctype == "config":
                    state["preset"] = _clean_preset(cmd.get("preset"))
                    await send_json({"type": "config", "preset": state["preset"]})
                elif ctype == "pause":
                    if state["source"] is not None:
                        state["paused"] = bool(cmd.get("paused", True))
                        state["source"].set_paused(state["paused"])
                    await send_json({"type": "paused", "paused": state["paused"]})
                elif ctype == "start":
                    state["preset"] = _clean_preset(cmd.get("preset", state["preset"]))
                    if not engine.ready:
                        await send_json({"type": "error", "code": "loading",
                                         "message": "โมเดลยังโหลดไม่เสร็จ กรุณารอสักครู่"})
                        continue
                    await stop_pipeline()
                    try:
                        cam_index = int(cmd.get("camera", 0))
                    except Exception:
                        cam_index = 0
                    try:
                        cam_fps = float(PRESETS[state["preset"]]["fps"])
                        src = await run_in_threadpool(open_camera_source, cam_index, 640, 480, cam_fps)
                    except CameraError as exc:
                        await send_json({"type": "error", "code": "camera", "message": str(exc)})
                        continue
                    except Exception as exc:  # noqa: BLE001
                        await send_json({"type": "error", "code": "camera", "message": f"เปิดกล้องไม่สำเร็จ: {exc}"})
                        continue
                    state["source"] = src
                    state["paused"] = False
                    gen = state["generation"]
                    state["task"] = asyncio.create_task(sender(gen, src, cam_index))
                    await send_json({
                        "type": "started", "camera": cam_index, "width": src.width, "height": src.height,
                        "preset": state["preset"], "name": src.name,
                        "fps": round(float(getattr(src, "fps", 0.0) or 0.0), 1),
                    })
                elif ctype == "stop":
                    await stop_pipeline()
                    state["paused"] = False
                    await send_json({"type": "stopped"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001
            print(f"[ws/webcam] closed: {exc}", flush=True)
        finally:
            await stop_pipeline()

    return app

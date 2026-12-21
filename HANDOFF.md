# Deep-Live-Cam Web: handoff (2026-12-21)

This folder is a copy of `C:\Users\e2meeting\Deep-Live-Cam\webapp` taken on 2026-12-21. It holds two pieces of work: a **120 fps mode** and a **UI redesign**. None of it is committed to git in the original repo yet.

## Run it

Double-click `run-web.bat`, then open http://localhost:8000.

- The copy borrows the original project's `venv` and `models` (set in `run-web.bat` via `DLC_HOME` / `DLC_MODELS_DIR`). The ArcFace and SCRFD models are read from `%USERPROFILE%\.insightface\models\buffalo_l`.
- Only one server can use ports 8000/8443 at a time. Stop any other copy first (for example the old server, process 6928), or run `run-web.bat --port 8001 --https-port 8444`.
- After an update, press Ctrl+F5 once so the browser drops its cached files.

## 1. 120 fps mode

There is a new preset, **120 fps** (`ultra`). It is built for a strong machine: an NVIDIA GPU, a camera that delivers 60 or 120 fps, and a 120 Hz display. The real ceiling is the lowest of camera fps, display Hz and machine speed.

| File | Change |
|---|---|
| `server.py` | `ultra` preset. Server camera asks the camera for the preset's frame rate. The sender waits on a thread condition instead of `asyncio.sleep`, which on Windows rounds every wait up to ~15.6 ms and had capped the stream at 64-80 fps. |
| `engine.py` | At 60 fps and above, switches to the async worker by itself (unless `--swap-mode sync`). On NVIDIA it skips `webapp/vendor` (DirectML), uses the venv's onnxruntime-gpu with CUDA, and runs face detection on the GPU. Adds `--provider tensorrt` (fp16, engine cache in `data/trt-cache/`). |
| `run.py` | `--provider tensorrt`; passes the provider to the engine before import. |
| `static/app.js` | Up to 2 frames in flight at 60 fps and above. Never sends the same camera frame twice (`requestVideoFrameCallback`). Asks the browser camera for a higher frame rate. |

Measured on this machine (Ryzen 5 7535U + Radeon 660M, DirectML, fake camera at 120 fps):

- Server-camera path: **116 fps** (81 fps before the sleep fix). Other presets unchanged (30 / 24 fps).
- Browser path, unpaced: ~200 fps with 1 frame in flight, ~240 fps with 2.
- The swapped face itself refreshes only ~5 times per second on the 660M. That is the GPU's limit, not the app's.

## 2. UI redesign

- **Layout:** the live video is the centerpiece, with large meters under it. All controls sit in one rail on the right: source face, then camera, then mode. Phone setup and technical details fold away.
- **Colours:** deep ink ground, ice text, one hot-pink accent. The old purple gradients are gone.
- **Smoother feel:**
  - The video fades in.
  - The camera selector slides between its two options.
  - Toasts slide out instead of vanishing.
  - Controls, chips and the cursor fade out after ~2.5 s without movement while watching.
  - On-screen numbers refresh ~5x per second instead of every frame, so they no longer flicker.
- **Server fix:** `/static` files are sent with `Cache-Control: no-cache`. Before this, browsers kept old `app.js`/`style.css` against a new `index.html`.
- Checked by screenshot at 1440 px (idle and live) and at 400 px phone width, with no sideways scroll.

## Not done or not verified

- **Never run on an NVIDIA machine.** The CUDA/TensorRT path has not been tested on real hardware. Only the detection of onnxruntime-gpu in the venv was checked.
- **Not committed.** To keep the work, commit it in `C:\Users\e2meeting\Deep-Live-Cam`. This copy does not include git history.
- `data/` holds the saved source face, emap caches and the local self-signed HTTPS cert and key (`data/certs/`). Don't share this folder outside this machine without removing `data/certs/key.pem`.
- Edits to `engine.py`, `server.py` and `app.js` (preview-speed optimisations) appeared during the session from outside it. They are included here as they were on disk.

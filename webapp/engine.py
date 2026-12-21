"""Lean, low-latency face-swap engine for Deep-Live-Cam Web.

This module runs the exact same model stack as Deep-Live-Cam
(SCRFD ``det_10g`` detection -> ArcFace ``w600k_r50`` source embedding ->
``inswapper_128`` swap with a feathered fast paste-back) directly on
onnxruntime, without the desktop UI stack (insightface / PySide6).  That keeps
startup light and gives us tight control over CPU use, threading and power.

Design goals (see README):
  * never queue frames        - the caller feeds one frame at a time and gets
                                one JPEG back; stale frames are simply dropped
  * detect less, track between - SCRFD runs every N frames (auto tuned) while a
                                sub-millisecond phase-correlation tracker keeps
                                the 5 key points glued to the face in between
  * skip unchanged frames     - optional "idle skip" for near-static scenes
  * low-power ONNX Runtime    - bounded intra-op threads, no spin-waiting
"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Keep OpenMP worker threads from busy-spinning between inferences (saves power).
# Must be set before onnxruntime is imported.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

WEBAPP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(WEBAPP_DIR)
DATA_DIR = os.environ.get("DLC_WEB_DATA_DIR") or os.path.join(WEBAPP_DIR, "data")
SAMPLES_DIR = os.path.join(WEBAPP_DIR, "samples")

# Optional bundled onnxruntime-directml (webapp/vendor) so the desktop app's
# onnxruntime-gpu install in the shared venv is left untouched. Putting it
# first on sys.path makes ``import onnxruntime`` load the DirectML build.
_VENDOR_DIR = os.path.join(WEBAPP_DIR, "vendor")
# Requested provider (set by run.py from --provider before this import).
_WANT_PROVIDER = (os.environ.get("DLC_WEB_PROVIDER") or "auto").lower()


def _nvidia_gpu_present() -> bool:
    return shutil.which("nvidia-smi") is not None


def _system_ort_has_cuda() -> bool:
    """True when the venv's own onnxruntime (not webapp/vendor) is the GPU
    build with the CUDA provider library. find_spec does not import it."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("onnxruntime")
        locs = list(spec.submodule_search_locations or []) if spec else []
    except Exception:
        return False
    for d in locs:
        capi = os.path.join(d, "capi")
        for name in ("onnxruntime_providers_cuda.dll", "libonnxruntime_providers_cuda.so"):
            if os.path.isfile(os.path.join(capi, name)):
                return True
    return False


def _register_cuda_dll_dirs() -> None:
    """Same DLL search setup as the desktop run.py: Python ignores PATH for
    native deps of extension modules, so onnxruntime-gpu needs
    os.add_dll_directory() to find cuDNN/cuBLAS (torch cu132 wheel or the
    nvidia-* pip packages)."""
    if sys.platform != "win32":
        return
    site = os.path.join(sys.prefix, "Lib", "site-packages")
    torch_lib = os.path.join(site, "torch", "lib")
    dirs = [torch_lib]
    if os.path.isfile(os.path.join(torch_lib, "cudart64_13.dll")):
        tk = os.environ.get("CUDA_PATH_V13_2")
        if tk and os.path.isdir(tk):
            os.environ["CUDA_PATH"] = os.environ["CUDA_HOME"] = tk
            dirs.extend([os.path.join(tk, "bin"), os.path.join(tk, "bin", "x64")])
    else:
        nv = os.path.join(site, "nvidia")
        if os.path.isdir(nv):
            for pkg in os.listdir(nv):
                b = os.path.join(nv, pkg, "bin")
                if os.path.isdir(b):
                    dirs.append(b)
    for d in reversed(dirs):
        if os.path.isdir(d):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            try:
                _DLL_HANDLES.append(os.add_dll_directory(d))
            except OSError:
                pass


_DLL_HANDLES: List[Any] = []
# NVIDIA machines: the venv's onnxruntime-gpu (CUDA / TensorRT) is far faster
# than DirectML, so skip the vendored DirectML build there. AMD/Intel keep it.
_USE_NVIDIA_ORT = _WANT_PROVIDER in ("cuda", "tensorrt") or (
    _WANT_PROVIDER == "auto" and _nvidia_gpu_present() and _system_ort_has_cuda()
)
if _USE_NVIDIA_ORT:
    _register_cuda_dll_dirs()
elif (
    os.environ.get("DLC_WEB_NO_VENDOR") != "1"
    and os.path.isfile(os.path.join(_VENDOR_DIR, "onnxruntime", "__init__.py"))
):
    sys.path.insert(0, _VENDOR_DIR)

import cv2
import numpy as np
import onnxruntime as ort

# --------------------------------------------------------------------------
# Model discovery
# --------------------------------------------------------------------------

def _first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        try:
            if p and os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
                return p
        except OSError:
            continue
    return None


def models_root() -> str:
    return os.environ.get("DLC_MODELS_DIR") or os.path.join(REPO_DIR, "models")


def insightface_root() -> str:
    return os.environ.get("DLC_INSIGHTFACE_DIR") or os.path.join(
        os.path.expanduser("~"), ".insightface", "models", "buffalo_l"
    )


def find_models() -> Dict[str, Optional[str]]:
    """Locate the ONNX models. Shares Deep-Live-Cam's ``models/`` folder and
    the usual insightface ``buffalo_l`` cache so nothing is downloaded twice.

    ``swap`` is the fp32 model, ``swap_fp16`` the half-precision export (about
    2x faster on DirectML / CUDA, identical maths when a GPU provider runs it).
    """
    mr = models_root()
    ir = insightface_root()
    swap = _first_existing([
        os.path.join(mr, "inswapper_128.onnx"),
        os.path.join(WEBAPP_DIR, "models", "inswapper_128.onnx"),
    ])
    swap_fp16 = _first_existing([
        os.path.join(mr, "inswapper_128_fp16.onnx"),
        os.path.join(WEBAPP_DIR, "models", "inswapper_128_fp16.onnx"),
    ])
    det = _first_existing([
        os.path.join(mr, "buffalo_l", "det_10g.onnx"),
        os.path.join(ir, "det_10g.onnx"),
    ])
    rec = _first_existing([
        os.path.join(mr, "buffalo_l", "w600k_r50.onnx"),
        os.path.join(ir, "w600k_r50.onnx"),
    ])
    return {"swap": swap, "swap_fp16": swap_fp16, "det": det, "rec": rec}


def missing_models() -> List[str]:
    m = find_models()
    missing = []
    if not (m.get("swap") or m.get("swap_fp16")):
        missing.append("swap (inswapper_128.onnx)")
    if not m.get("det"):
        missing.append("det (buffalo_l/det_10g.onnx)")
    if not m.get("rec"):
        missing.append("rec (buffalo_l/w600k_r50.onnx)")
    return missing


# --------------------------------------------------------------------------
# Face alignment (closed-form Umeyama similarity transform, no scikit-image)
# --------------------------------------------------------------------------

ARC_FACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def estimate_norm(lmk: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Return the 2x3 affine matrix that aligns 5 landmarks to arcface space."""
    assert lmk.shape == (5, 2)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst = ARC_FACE_DST * ratio
    dst[:, 0] += diff_x
    src = np.asarray(lmk, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / src.shape[0]
    U, S, Vt = np.linalg.svd(A)
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[1] = -1.0
    s = float((S * d).sum() / src_demean.var(axis=0).sum())
    U = np.asarray(U)
    Vt = np.asarray(Vt)
    R = np.dot(U, np.dot(np.diag(d), Vt))
    T = np.eye(3, dtype=np.float64)
    T[:2, :2] = s * R
    T[:2, 2] = dst_mean - T[:2, :2].dot(src_mean)
    return T[:2, :].astype(np.float32)


def norm_crop2(img: np.ndarray, landmark: np.ndarray, image_size: int = 112) -> Tuple[np.ndarray, np.ndarray]:
    M = estimate_norm(landmark, image_size)
    warped = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return warped, M


def norm_crop(img: np.ndarray, landmark: np.ndarray, image_size: int = 112) -> np.ndarray:
    return norm_crop2(img, landmark, image_size)[0]


# --------------------------------------------------------------------------
# Feathered fast paste-back (adapted from Deep-Live-Cam's face_swapper.py)
# --------------------------------------------------------------------------

_SOFT_ALPHA_CACHE: Dict[int, np.ndarray] = {}


def _soft_alpha(size: int) -> np.ndarray:
    """Elliptical, Gaussian-feathered alpha template in aligned-face space."""
    alpha = _SOFT_ALPHA_CACHE.get(size)
    if alpha is None:
        center = (size // 2, size // 2)
        axes = (int(size * 0.44), int(size * 0.44))
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(mask, (31, 31), 12)
        _SOFT_ALPHA_CACHE[size] = alpha
    return alpha


def prepare_swap_texture(bgr_fake: np.ndarray) -> np.ndarray:
    """Pre-multiply a swapped face by its feathered alpha mask once per
    inference result (BGRA uint8, alpha in the 4th channel).

    It depends only on the swapped texture, not on the frame, so the async
    worker builds it once while the preview thread reuses it at camera rate.
    """
    alpha = _soft_alpha(bgr_fake.shape[0])
    alpha3 = cv2.merge([alpha, alpha, alpha])
    prem = cv2.multiply(bgr_fake, alpha3, scale=1.0 / 255.0)
    return np.ascontiguousarray(np.dstack([prem, alpha]))


def fast_paste_back(
    target_img: np.ndarray,
    bgr_fake: np.ndarray,
    M: np.ndarray,
    tex: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Paste ``bgr_fake`` back onto ``target_img`` in-place.

    Only works on the face's bounding box in output coordinates and blends
    with a precomputed feathered template, so cost scales with face size
    instead of frame size. ``tex`` is the result of
    :func:`prepare_swap_texture` for ``bgr_fake``: warping the premultiplied
    BGRA texture once replaces the per-frame fake warp + alpha warp +
    ``fake * alpha`` multiply (the dominant cost in the async preview loop).
    """
    if tex is None:
        tex = prepare_swap_texture(bgr_fake)
    h, w = target_img.shape[:2]
    face_h, face_w = tex.shape[:2]
    IM = cv2.invertAffineTransform(M)
    corners = np.array([[0, 0], [face_w, 0], [face_w, face_h], [0, face_h]], dtype=np.float32)
    transformed = corners @ IM[:, :2].T + IM[:, 2]
    x1 = int(np.floor(transformed[:, 0].min()))
    x2 = int(np.ceil(transformed[:, 0].max()))
    y1 = int(np.floor(transformed[:, 1].min()))
    y2 = int(np.ceil(transformed[:, 1].max()))
    if x1 >= x2 or y1 >= y2:
        return target_img
    pad = 2
    y1p, y2p = max(0, y1 - pad), min(h, y2 + pad + 1)
    x1p, x2p = max(0, x1 - pad), min(w, x2 + pad + 1)
    if x1p >= x2p or y1p >= y2p:
        return target_img
    IM_crop = IM.copy()
    IM_crop[0, 2] -= x1p
    IM_crop[1, 2] -= y1p
    crop_w, crop_h = x2p - x1p, y2p - y1p
    warped = cv2.warpAffine(
        tex, IM_crop, (crop_w, crop_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    b, g, r, alpha = cv2.split(warped)
    inv_alpha = cv2.bitwise_not(alpha)
    inv3 = cv2.merge([inv_alpha, inv_alpha, inv_alpha])
    target_crop = target_img[y1p:y2p, x1p:x2p]
    a_tgt = cv2.multiply(target_crop, inv3, scale=1.0 / 255.0)
    target_img[y1p:y2p, x1p:x2p] = cv2.add(cv2.merge([b, g, r]), a_tgt)
    return target_img


# --------------------------------------------------------------------------
# SCRFD detector (port of insightface's SCRFD decoding, single input size)
# --------------------------------------------------------------------------

def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """Minimal, allocation-conscious SCRFD inference wrapper."""

    def __init__(self, session: ort.InferenceSession, det_thresh: float = 0.5, nms_thresh: float = 0.4):
        self.session = session
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        outs = session.get_outputs()
        self.output_names = [o.name for o in outs]
        self.batched = len(outs[0].shape) == 3
        n = len(outs)
        self.use_kps = False
        self._num_anchors = 1
        if n == 6:
            self.fmc, self.strides, self._num_anchors = 3, [8, 16, 32], 2
        elif n == 9:
            self.fmc, self.strides, self._num_anchors, self.use_kps = 3, [8, 16, 32], 2, True
        elif n == 10:
            self.fmc, self.strides = 5, [8, 16, 32, 64, 128]
        elif n == 15:
            self.fmc, self.strides, self.use_kps = 5, [8, 16, 32, 64, 128], True
        else:
            raise ValueError(f"Unsupported SCRFD output count: {n}")
        self._centers: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._det_img_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _centers_for(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            if self._num_anchors > 1:
                c = np.stack([c] * self._num_anchors, axis=1).reshape(-1, 2)
            self._centers[key] = c
        return c

    def detect(
        self,
        img: np.ndarray,
        input_size: Tuple[int, int] = (320, 320),
        det_thresh: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        threshold = self.det_thresh if det_thresh is None else float(det_thresh)
        in_w, in_h = int(input_size[0]), int(input_size[1])
        h, w = img.shape[:2]
        im_ratio = float(h) / float(w)
        model_ratio = float(in_h) / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / float(h)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_key = (in_w, in_h)
        det_img = self._det_img_cache.get(pad_key)
        if det_img is None:
            det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
            self._det_img_cache[pad_key] = det_img
        det_img[:] = 0
        det_img[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_list, bboxes_list, kpss_list = [], [], []
        fmc = self.fmc
        for idx, stride in enumerate(self.strides):
            if self.batched:
                scores = np.asarray(outs[idx][0]).reshape(-1)
                bbox_preds = np.asarray(outs[idx + fmc][0]).reshape(-1, 4) * stride
                kps_preds = (
                    np.asarray(outs[idx + fmc * 2][0]).reshape(-1, 10) * stride if self.use_kps else None
                )
            else:
                scores = np.asarray(outs[idx]).reshape(-1)
                bbox_preds = np.asarray(outs[idx + fmc]).reshape(-1, 4) * stride
                kps_preds = (
                    np.asarray(outs[idx + fmc * 2]).reshape(-1, 10) * stride if self.use_kps else None
                )
            pos = np.where(scores >= threshold)[0]
            if pos.size == 0:
                continue
            centers = self._centers_for(in_h // stride, in_w // stride, stride)
            sel = centers[pos]
            x1 = sel[:, 0] - bbox_preds[pos, 0]
            y1 = sel[:, 1] - bbox_preds[pos, 1]
            x2 = sel[:, 0] + bbox_preds[pos, 2]
            y2 = sel[:, 1] + bbox_preds[pos, 3]
            bboxes_list.append(np.stack([x1, y1, x2, y2], axis=-1))
            scores_list.append(scores[pos])
            if self.use_kps:
                kp = np.empty((pos.size, 5, 2), dtype=np.float32)
                kpp = kps_preds[pos]
                for i in range(5):
                    kp[:, i, 0] = sel[:, 0] + kpp[:, i * 2]
                    kp[:, i, 1] = sel[:, 1] + kpp[:, i * 2 + 1]
                kpss_list.append(kp)
        if not scores_list:
            return (
                np.empty((0, 5), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
            )
        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list) / det_scale
        pre = np.hstack((bboxes, scores[:, None])).astype(np.float32)
        order = np.argsort(-pre[:, 4], kind="stable")
        pre = pre[order]
        if self.use_kps:
            kpss = np.concatenate(kpss_list)[order] / det_scale
        else:
            kpss = np.empty((0, 5, 2), dtype=np.float32)
        keep = _nms(pre, self.nms_thresh)
        return pre[keep], (kpss[keep] if self.use_kps else kpss)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------

IDLE_SKIP_THRESHOLD = 0.40     # mean |diff| (0-255) of a 32x18 grayscale thumb
TRACK_MIN_RESPONSE = 0.12      # phase-correlation confidence to trust tracking
TRACK_TEMPLATE_SIZE = 64
AUTO_DETECT_INTERVAL_MAX = 4
AUTO_DETECT_BUDGET_MS = 8.0    # wanted average detection cost per frame

# ---- face-detection accuracy tuning (accuracy per ms / per watt) ----------
# SCRFD accepts any 32-multiple input shape. Fitting the input to the frame's
# aspect ratio spends the whole pixel budget on the camera image instead of
# zero-padding a square: a 320 square budget becomes ~448x256 on 16:9 (~1.4x
# more pixels per face at the same speed). ``det_size`` stays an "equivalent
# square side" so the CLI meaning does not change.
DET_DIM_STEP = 32
DET_MAX_SIDE = 640
# Below this mean luma the frame is dark enough that a cheap LAB-CLAHE pass on
# the detector input recovers faces the raw image loses (tested: dark recall
# 0.979 -> 0.996, far+dark 0.972 -> 1.000).
DET_LOW_LIGHT_LUMA = 85.0
# Second-stage detector pass on a square crop around the picked face: gives
# the face ~2.5x more pixels in the input and sharpens the 5 alignment
# landmarks (mean error ~1.16px -> ~0.94px) for ~10-20ms per detection.
DET_REFINE_SIZE = 160
DET_REFINE_EXPAND = 1.9
DET_REFINE_THRESH = 0.45
DET_REFINE_MIN_IOU = 0.30


def adaptive_det_size(frame_w: int, frame_h: int, budget: int) -> Tuple[int, int]:
    """Pick an aspect-matched SCRFD input (multiples of 32) whose area is close
    to ``budget**2`` so the face gets the most pixels without letterbox waste."""
    budget = max(DET_DIM_STEP, int(budget))
    fw, fh = max(1, int(frame_w)), max(1, int(frame_h))
    aspect = float(fw) / float(fh)
    area = float(budget * budget)
    step = float(DET_DIM_STEP)
    if aspect >= 1.0:
        short = round(math.sqrt(area / aspect) / step) * DET_DIM_STEP
        short = max(DET_DIM_STEP, int(short))
        if short * aspect > DET_MAX_SIDE:
            long_side = DET_MAX_SIDE
            short = max(DET_DIM_STEP, int(round((DET_MAX_SIDE / aspect) / step) * DET_DIM_STEP))
        else:
            long_side = int(round(short * aspect / step) * DET_DIM_STEP)
        return max(DET_DIM_STEP, min(DET_MAX_SIDE, long_side)), max(DET_DIM_STEP, min(DET_MAX_SIDE, short))
    short = round(math.sqrt(area * aspect) / step) * DET_DIM_STEP
    short = max(DET_DIM_STEP, int(short))
    if short / aspect > DET_MAX_SIDE:
        short = max(DET_DIM_STEP, int(round((DET_MAX_SIDE * aspect) / step) * DET_DIM_STEP))
        long_side = DET_MAX_SIDE
    else:
        long_side = int(round((short / aspect) / step) * DET_DIM_STEP)
    return max(DET_DIM_STEP, min(DET_MAX_SIDE, short)), max(DET_DIM_STEP, min(DET_MAX_SIDE, long_side))


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1, yy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    xx2, yy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, xx2 - xx1), max(0.0, yy2 - yy1)
    inter = iw * ih
    ua = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])) + (
        float(b[2]) - float(b[0])
    ) * (float(b[3]) - float(b[1])) - inter
    return inter / ua if ua > 0 else 0.0

# If one swap inference takes longer than this, frame-synchronous swapping
# cannot keep up with a camera. The engine then switches to "async" mode:
# the swap model runs continuously in a worker thread (always on the newest
# crop) while the preview pastes the freshest swapped texture (plus live
# tracking) at camera rate. See README "ทำไมไม่กระตุก".
ASYNC_SWAP_THRESHOLD_MS = 45.0


class EngineError(RuntimeError):
    pass


class SourceFace:
    def __init__(self, embedding: np.ndarray, latent: np.ndarray, thumb_jpeg: bytes, score: float, label: str = ""):
        self.embedding = embedding          # (512,) float32, L2-normalised
        self.latent = latent                # (1, 512) float32, L2-normalised
        self.thumb_jpeg = thumb_jpeg
        self.score = float(score)
        self.label = label

    def thumb_data_url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.thumb_jpeg).decode("ascii")


@dataclass
class ProcessOptions:
    quality: int = 65
    # sync mode: force a face detection every N frames (0 = auto tuned)
    detect_interval: int = 0
    idle_skip: bool = False
    # sync mode: cap detection interval; async mode: minimum time between detections (ms, 0 = auto)
    detect_period_ms: int = 0
    # 0 = as fast as the device allows; >0 caps how often the swap model refreshes (eco)
    swap_fps: float = 0.0
    # Preview frame rate the caller is aiming for (0 = unknown). Used to move
    # from sync to async mode when a synchronous swap cannot fit the budget.
    target_fps: float = 0.0


# At or above this preview rate the engine always uses the async worker (in
# auto swap mode): synchronous detection + swap + paste + encode cannot fit an
# 8-16 ms frame even on fast GPUs, while the async preview path runs no ONNX
# at all and the worker still refreshes the face nearly every frame there.
ASYNC_TARGET_FPS = 60.0


def _cuda_usable() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        import subprocess
        res = subprocess.run([exe, "-L"], capture_output=True, timeout=3)
        return res.returncode == 0 and b"GPU" in res.stdout
    except Exception:
        return False


def resolve_providers(requested: str = "auto") -> List[str]:
    available = ort.get_available_providers()
    req = (requested or "auto").lower()
    if req == "cpu":
        return ["CPUExecutionProvider"]
    if req == "tensorrt":
        # Opt-in: builds a TensorRT engine on first start (can take minutes,
        # cached in data/trt-cache afterwards). Falls back to CUDA, then CPU.
        out = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider") if p in available]
        return out + ["CPUExecutionProvider"]
    if req == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    if req == "dml":
        return ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in available else ["CPUExecutionProvider"]
    if req == "coreml":
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"] if "CoreMLExecutionProvider" in available else ["CPUExecutionProvider"]
    if req == "openvino":
        return ["OpenVINOExecutionProvider", "CPUExecutionProvider"] if "OpenVINOExecutionProvider" in available else ["CPUExecutionProvider"]
    # auto: CUDA (NVIDIA) > CoreML (Apple) > DirectML (AMD/Intel/NVIDIA on Windows) > CPU
    if "CUDAExecutionProvider" in available and _cuda_usable():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if sys.platform == "darwin" and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if "OpenVINOExecutionProvider" in available:
        return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class FaceSwapEngine:
    """Single shared engine. All public methods are serialised by a lock."""

    def __init__(
        self,
        threads: int = 4,
        det_size: int = 320,
        provider: str = "auto",
        det_thresh: float = 0.35,
        data_dir: Optional[str] = None,
        swap_mode: str = "auto",
    ):
        self.threads = max(1, int(threads))
        self.det_size = int(det_size)
        self.requested_provider = provider
        self.det_thresh = float(det_thresh)
        self.data_dir = data_dir or DATA_DIR
        self.swap_mode_pref = (swap_mode or "auto").lower()
        self._lock = threading.RLock()

        self._ready = False
        self._loading = False
        self._error: Optional[str] = None
        self._providers: List[str] = []
        self._models: Dict[str, Optional[str]] = find_models()
        self._emap: Optional[np.ndarray] = None
        self._det_session: Optional[ort.InferenceSession] = None
        self._rec_session: Optional[ort.InferenceSession] = None
        self._swap_session: Optional[ort.InferenceSession] = None
        self._detector: Optional[SCRFDDetector] = None
        self._clahe: Optional[cv2.CLAHE] = None
        self._swap_inputs: Tuple[str, str] = ("", "")
        self._swap_output: str = ""
        self._swap_size: int = 128
        self._rec_input: str = ""
        self._swap_model_name: str = ""

        # source & tracking state
        self._source: Optional[SourceFace] = None
        self._bbox: Optional[np.ndarray] = None
        self._kps: Optional[np.ndarray] = None
        self._since_det: int = 0
        self._auto_interval: int = 2
        self._det_ema: Optional[float] = None
        self._proc_ema: float = 0.0
        self._track_rect: Optional[Tuple[int, int, int, int]] = None
        self._track_tmpl: Optional[np.ndarray] = None
        # absolute tracking reference (landmarks/bbox/cumulative motion at the
        # moment the template was captured); lets every tracked frame compare
        # directly against the reference with a single ROI pass.
        self._track_ref_kps: Optional[np.ndarray] = None
        self._track_ref_bbox: Optional[np.ndarray] = None
        self._track_ref_dx: float = 0.0
        self._track_ref_dy: float = 0.0
        self._hann: Optional[np.ndarray] = None
        self._raw_sig: Optional[np.ndarray] = None
        self._last_jpeg: Optional[bytes] = None
        self._last_meta: Optional[Dict[str, Any]] = None
        self._stats = {"frames": 0, "skipped": 0, "detections": 0, "swaps": 0, "started_at": time.time()}

        self._det_lock = threading.Lock()

        # async-mode state (worker thread owns detection + swap inferences;
        # the request thread only tracks + pastes + encodes)
        self._async_mode: bool = False
        self._job_cv = threading.Condition()
        self._pending_job: Optional[Tuple[int, np.ndarray, SourceFace]] = None
        self._worker_stop = False
        self._worker: Optional[threading.Thread] = None
        self._result_lock = threading.Lock()
        self._generation: int = 0
        self._swap_result: Optional[Tuple[int, np.ndarray, float, np.ndarray]] = None  # (generation, bgr_fake, finished_at, premultiplied BGRA texture)
        self._last_preview_at: float = 0.0
        self._swap_ema_ms: float = 0.0
        self._swap_min_period_s: float = 0.0
        self._last_infer_start: float = 0.0
        self._shared_lock = threading.Lock()
        self._frame_seq: int = 0
        self._frame_epoch: int = 0
        self._latest_raw: Optional[Tuple[int, int, np.ndarray]] = None  # (epoch, seq, raw frame copy)
        self._det_result: Optional[Tuple[int, int, bool, Optional[np.ndarray], Optional[np.ndarray], float, float]] = None
        self._det_requested: bool = True
        self._det_period_s: float = 0.45
        self._next_det_due: float = 0.0
        self._det_finish_time: float = 0.0
        self._last_det_seq: int = -1
        self._last_consumed_det_seq: int = -1
        self._cum_dx: float = 0.0
        self._cum_dy: float = 0.0
        self._cum_history: List[Tuple[int, float, float]] = []

    # ------------------------------------------------------------------ load
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def loading(self) -> bool:
        return self._loading

    @property
    def error(self) -> Optional[str]:
        return self._error

    def load(self) -> bool:
        """Load the ONNX models. Safe to call once from a background thread."""
        with self._lock:
            if self._ready:
                return True
            if self._loading:
                return False
            self._loading = True
            self._error = None
        try:
            models = find_models()
            self._models = models
            missing = missing_models()
            if missing:
                raise EngineError("ไม่พบไฟล์โมเดล: " + ", ".join(missing) + " (ดูวิธีติดตั้งใน README.md)")
            os.makedirs(self.data_dir, exist_ok=True)

            # Detector + recogniser always run on the CPU: SCRFD at 320x320
            # takes ~30 ms on 4 threads, is only run every few frames, and
            # keeping it off the GPU lets it overlap with the swap inference.
            cpu = ["CPUExecutionProvider"]
            swap_providers = resolve_providers(self.requested_provider)
            self._providers = list(swap_providers)
            # On NVIDIA, SCRFD on CUDA takes ~1-3 ms instead of 20-60 ms on
            # the CPU, which leaves the single async worker free to refresh
            # the swap almost every frame (needed for the 120 fps preset).
            # TensorRT is not used for it: the detector input is
            # aspect-matched (dynamic shapes) and would rebuild engines.
            det_providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in swap_providers
                else cpu
            )

            det_session = self._make_session(models["det"], det_providers)
            self._detector = SCRFDDetector(det_session, det_thresh=self.det_thresh)
            self._det_session = det_session

            rec_session = self._make_session(models["rec"], cpu)
            self._rec_input = rec_session.get_inputs()[0].name
            self._rec_session = rec_session

            # Prefer the fp16 export on any GPU provider (≈2x faster on DirectML).
            swap_path = models["swap"]
            # TensorRT builds its own fp16 engine from the fp32 graph.
            if (
                swap_providers[0] not in ("CPUExecutionProvider", "TensorrtExecutionProvider")
                and models.get("swap_fp16")
            ):
                swap_path = models["swap_fp16"]
            self._models["swap_used"] = swap_path
            swap_session = self._make_session(swap_path, swap_providers)
            ins = swap_session.get_inputs()
            self._swap_inputs = (ins[0].name, ins[1].name)
            self._swap_output = swap_session.get_outputs()[0].name
            self._swap_session = swap_session
            self._swap_model_name = os.path.basename(swap_path)
            self._providers = list(swap_session.get_providers())
            try:
                shp = ins[0].shape
                self._swap_size = int(shp[2]) if shp and isinstance(shp[2], int) else 128
            except Exception:
                self._swap_size = 128

            self._emap = self._load_emap(swap_path)
            self._hann = cv2.createHanningWindow((TRACK_TEMPLATE_SIZE, TRACK_TEMPLATE_SIZE), cv2.CV_32F)
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

            ok = self._warmup()
            if not ok:
                raise EngineError("ทดสอบรันโมเดลไม่สำเร็จ (ดู log ด้านบน)")

            with self._lock:
                self._ready = True
                self._loading = False
            self._restore_source()
            if self._async_mode and self._worker is None:
                self._worker = threading.Thread(target=self._worker_loop, name="dlc-web-swap", daemon=True)
                self._worker.start()
            print(
                f"[engine] ready | swap={self._providers[0] if self._providers else '?'} "
                f"| mode={'async' if self._async_mode else 'sync'} "
                f"| threads={self.threads} | det_size={self.det_size} (aspect-matched) "
                f"| det_thresh={self.det_thresh:.2f} | model={self._swap_model_name} "
                f"| warm_swap={self._swap_ema_ms:.0f}ms",
                flush=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._error = str(exc)
                self._loading = False
                self._ready = False
            print(f"[engine] load failed: {exc}", flush=True)
            return False

    def _make_session(self, path: str, providers: List[str], dml: bool = False) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        # SCRFD's exported graph declares 640x640 output shapes; running it at
        # 320 makes ORT print harmless shape-mismatch warnings. Silence them.
        so.log_severity_level = 3
        # No busy-spin between operations: the process sleeps between frames.
        for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
            try:
                so.add_session_config_entry(key, "0")
            except Exception:
                pass
        if any("DmlExecutionProvider" in p for p in providers):
            # Recommended DirectML settings (slightly lower per-run overhead).
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        return ort.InferenceSession(path, sess_options=so, providers=self._provider_options(providers))

    def _provider_options(self, providers: List[str]) -> List[Any]:
        """Attach low-latency options to the NVIDIA providers."""
        out: List[Any] = []
        for p in providers:
            if p == "CUDAExecutionProvider":
                out.append((p, {
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "do_copy_in_default_stream": "1",
                    "arena_extend_strategy": "kSameAsRequested",
                }))
            elif p == "TensorrtExecutionProvider":
                cache = os.path.join(self.data_dir, "trt-cache")
                os.makedirs(cache, exist_ok=True)
                out.append((p, {
                    "trt_fp16_enable": "1",
                    "trt_engine_cache_enable": "1",
                    "trt_engine_cache_path": cache,
                    "trt_timing_cache_enable": "1",
                    "trt_timing_cache_path": cache,
                }))
            else:
                out.append(p)
        return out

    def _load_emap(self, swap_path: str) -> np.ndarray:
        """The swap model's last initializer is the 512x512 embedding projection
        matrix (``emap``). Extract it once and cache as .npy (much faster than
        re-parsing the 550 MB ONNX graph on every start)."""
        try:
            st = os.stat(swap_path)
            key = f"{os.path.basename(swap_path)}-{st.st_size}"
        except OSError:
            key = os.path.basename(swap_path)
        cache = os.path.join(self.data_dir, f"emap-{key}.npy")
        if os.path.isfile(cache):
            try:
                arr = np.load(cache)
                if arr.ndim == 2 and arr.shape[0] == 512:
                    return arr.astype(np.float32)
            except Exception:
                pass
        import onnx
        from onnx import numpy_helper
        model = onnx.load(swap_path)
        arr = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
        del model
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            np.save(cache, arr)
        except Exception:
            pass
        return arr

    def _warmup(self) -> bool:
        """Run each model once on dummy data, time the swap model and decide
        whether frame-synchronous swapping is viable (sync) or the async
        worker is needed to keep the preview fluid."""
        try:
            # Warm every input shape the detector will see (adaptive budget +
            # the 640-class source budget, landscape/portrait/4:3).
            for aspect_w, aspect_h in ((640, 360), (360, 640), (640, 480)):
                dummy = np.full((aspect_h, aspect_w, 3), 128, dtype=np.uint8)
                for budget in sorted({self.det_size, max(640, self.det_size)}):
                    self._detector.detect(dummy, adaptive_det_size(aspect_w, aspect_h, budget))
            dummy_crop = np.full((DET_REFINE_SIZE, DET_REFINE_SIZE, 3), 128, dtype=np.uint8)
            self._detector.detect(
                dummy_crop,
                (DET_REFINE_SIZE, DET_REFINE_SIZE),
                det_thresh=max(DET_REFINE_THRESH, self.det_thresh),
            )
            dummy_face = np.full((self._swap_size, self._swap_size, 3), 128, dtype=np.uint8)
            zero_latent = np.zeros((1, self._emap.shape[0] if self._emap is not None else 512), dtype=np.float32)
            times: List[float] = []
            for _ in range(3):
                t = time.perf_counter()
                self._run_swap_blob(dummy_face, zero_latent)
                times.append((time.perf_counter() - t) * 1000.0)
            # First run may include kernel compilation (DirectML): use the
            # fastest of the later runs as the steady-state swap cost.
            warm_ms = min(times[1:]) if len(times) > 1 else times[0]
            self._swap_ema_ms = warm_ms
            if self.swap_mode_pref == "async":
                self._async_mode = True
            elif self.swap_mode_pref == "sync":
                self._async_mode = False
            else:
                self._async_mode = warm_ms > ASYNC_SWAP_THRESHOLD_MS
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[engine] warmup failed: {exc}", flush=True)
            return False

    # ------------------------------------------------------------ swap worker
    def _run_swap_blob(self, aimg: np.ndarray, latent: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aimg, 1.0 / 255.0, (self._swap_size, self._swap_size), (0.0, 0.0, 0.0), swapRB=True
        )
        pred = self._swap_session.run(
            [self._swap_output],
            {self._swap_inputs[0]: blob, self._swap_inputs[1]: latent},
        )[0]
        bgr_fake = np.clip(pred.transpose((0, 2, 3, 1))[0] * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        return np.ascontiguousarray(bgr_fake)

    def _infer_swap(self, aimg: np.ndarray, src: SourceFace) -> np.ndarray:
        return self._run_swap_blob(aimg, src.latent)

    def _submit_job(self, aimg: np.ndarray, src: SourceFace) -> None:
        with self._job_cv:
            self._pending_job = (self._generation, aimg, src)
            self._job_cv.notify()

    def _invalidate_async(self) -> None:
        with self._result_lock:
            self._generation += 1
            self._swap_result = None
        with self._job_cv:
            self._pending_job = None

    def _cum_at(self, seq: int) -> Tuple[float, float]:
        for s, cx, cy in reversed(self._cum_history):
            if s == seq:
                return cx, cy
            if s < seq:
                break
        return self._cum_dx, self._cum_dy

    def _worker_loop(self) -> None:
        """Async mode: ONE worker owns every heavy inference (face detection
        and swap). That keeps them from fighting over the CPU/GPU, which on
        DirectML machines can otherwise multiply detection latency. Waits on a
        condition variable when there is nothing to do (paused camera), so an
        idle preview costs ~0% CPU/GPU."""
        while not self._worker_stop:
            now = time.perf_counter()

            # ---- 1) face detection due? --------------------------------
            with self._shared_lock:
                latest = self._latest_raw
                det_req = self._det_requested
                latest_epoch = latest[0] if latest is not None else -1
                latest_seq = latest[1] if latest is not None else -1
            due = now >= self._next_det_due and latest_seq != self._last_det_seq and latest_seq > 0
            if (det_req or due) and latest is not None and latest_seq > 0:
                raw = latest[2]
                with self._shared_lock:
                    self._det_requested = False
                    self._last_det_seq = latest_seq
                td = time.perf_counter()
                try:
                    with self._det_lock:
                        bbox, kps, dms = self._detect_face(raw)
                    pick = None if bbox is None or kps is None else (bbox, kps)
                except Exception as exc:  # noqa: BLE001
                    print(f"[engine] async detect failed: {exc}", flush=True)
                    pick = None
                    dms = (time.perf_counter() - td) * 1000.0
                dms = max(dms, 0.01)
                finish = time.perf_counter()
                with self._shared_lock:
                    self._det_result = (
                        latest_epoch, latest_seq, pick is not None,
                        None if pick is None else pick[0], None if pick is None else pick[1],
                        dms, finish,
                    )
                    self._det_finish_time = finish
                    self._next_det_due = finish + self._det_period_s
                continue

            # ---- 2) swap job ------------------------------------------
            if now < self._last_infer_start + self._swap_min_period_s:
                # Eco rate limit: wait, but stay responsive to new jobs and
                # let a due detection run while we wait.
                wait = self._last_infer_start + self._swap_min_period_s - now
                if self._next_det_due > now:
                    wait = min(wait, self._next_det_due - now)
                with self._job_cv:
                    self._job_cv.wait(max(0.005, min(wait, 0.2)))
                continue

            with self._job_cv:
                job = self._pending_job
                self._pending_job = None
            if job is None:
                timeout = 0.2
                if self._next_det_due > now:
                    timeout = max(0.005, min(timeout, self._next_det_due - now))
                with self._job_cv:
                    if self._pending_job is None and not self._worker_stop:
                        self._job_cv.wait(timeout)
                continue

            gen, aimg, src = job
            with self._result_lock:
                if gen != self._generation:
                    continue
            self._last_infer_start = time.perf_counter()
            t = time.perf_counter()
            try:
                bgr_fake = self._infer_swap(aimg, src)
            except Exception as exc:  # noqa: BLE001
                print(f"[engine] async swap failed: {exc}", flush=True)
                bgr_fake = None
            dt = (time.perf_counter() - t) * 1000.0
            self._swap_ema_ms = dt if self._swap_ema_ms == 0 else (0.8 * self._swap_ema_ms + 0.2 * dt)
            if bgr_fake is not None:
                # Built here, once per refresh, instead of twice per preview frame.
                tex = prepare_swap_texture(bgr_fake)
                with self._result_lock:
                    if gen == self._generation:
                        self._swap_result = (gen, bgr_fake, time.perf_counter(), tex)

    # ---------------------------------------------------------------- status
    def info(self) -> Dict[str, Any]:
        with self._lock:
            provider = self._providers[0] if self._providers else None
            return {
                "ready": self._ready,
                "loading": self._loading,
                "error": self._error,
                "provider": provider,
                "providers": list(self._providers),
                "threads": self.threads,
                "det_size": self.det_size,
                "det_thresh": round(self.det_thresh, 3),
                "swap_model": self._swap_model_name or None,
                "mode": ("async" if self._async_mode else "sync") if self._ready else None,
                "swap_ema_ms": round(self._swap_ema_ms, 1) if self._ready else None,
                "missing": missing_models() if not self._ready else [],
                "stats": dict(self._stats),
            }

    def source_info(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._source is None:
                return None
            return {
                "thumb": self._source.thumb_data_url(),
                "score": round(self._source.score, 3),
                "label": self._source.label,
            }

    # ---------------------------------------------------------------- source
    def set_source_from_bytes(self, data: bytes, label: str = "", persist: bool = True) -> Dict[str, Any]:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise EngineError("อ่านไฟล์รูปภาพไม่ได้ ลองใช้ไฟล์ JPG หรือ PNG")
        return self.set_source_image(img, label=label, persist=persist)

    def set_source_image(self, img: np.ndarray, label: str = "", persist: bool = True) -> Dict[str, Any]:
        with self._lock:
            if not self._ready:
                raise EngineError("โมเดลยังโหลดไม่เสร็จ")
            h, w = img.shape[:2]
            if max(h, w) > 1600:
                scale = 1600.0 / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            det_img, _mean = self._enhance_for_detection(img)
            src_shape = adaptive_det_size(det_img.shape[1], det_img.shape[0], max(640, self.det_size))
            with self._det_lock:
                dets, kpss = self._detector.detect(det_img, src_shape, det_thresh=max(0.40, self.det_thresh))
            if dets.shape[0] == 0 or kpss.shape[0] == 0:
                raise EngineError("ไม่พบใบหน้าในรูปภาพ ลองใช้รูปที่เห็นใบหน้าชัด ๆ หันหน้าเข้าหากล้อง")
            areas = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
            idx = int(np.argmax(areas))
            kps = kpss[idx].astype(np.float32)
            score = float(dets[idx, 4])
            aimg = norm_crop(img, kps, 112)
            blob = cv2.dnn.blobFromImage(aimg, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            emb = self._rec_session.run(None, {self._rec_input: blob})[0].reshape(-1).astype(np.float32)
            norm = float(np.linalg.norm(emb))
            if not np.isfinite(norm) or norm < 1e-6:
                raise EngineError("สกัดใบหน้าไม่สำเร็จ ลองใช้รูปอื่น")
            emb = emb / norm
            latent = (emb.reshape(1, -1) @ self._emap).astype(np.float32)
            latent /= np.linalg.norm(latent)
            thumb = norm_crop(img, kps, 160)
            ok, th = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            thumb_jpeg = th.tobytes() if ok else b""
            self._source = SourceFace(emb, latent, thumb_jpeg, score, label)
            self._reset_frame_state()
            self._invalidate_async()
            if persist:
                self._persist_source()
            return {"thumb": self._source.thumb_data_url(), "score": round(score, 3), "label": label}

    def clear_source(self) -> None:
        with self._lock:
            self._source = None
            self._reset_frame_state()
            self._invalidate_async()
            for name in ("source_embedding.npy", "source_thumb.jpg", "source_meta.json"):
                try:
                    os.remove(os.path.join(self.data_dir, name))
                except OSError:
                    pass

    def _persist_source(self) -> None:
        src = self._source
        if src is None:
            return
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            np.save(os.path.join(self.data_dir, "source_embedding.npy"), src.embedding)
            with open(os.path.join(self.data_dir, "source_thumb.jpg"), "wb") as fh:
                fh.write(src.thumb_jpeg)
            with open(os.path.join(self.data_dir, "source_meta.json"), "w", encoding="utf-8") as fh:
                json.dump({"score": src.score, "label": src.label}, fh)
        except OSError as exc:
            print(f"[engine] could not persist source: {exc}", flush=True)

    def _restore_source(self) -> None:
        emb_path = os.path.join(self.data_dir, "source_embedding.npy")
        if not os.path.isfile(emb_path) or self._emap is None:
            return
        try:
            emb = np.load(emb_path).reshape(-1).astype(np.float32)
            emb /= max(float(np.linalg.norm(emb)), 1e-6)
            latent = (emb.reshape(1, -1) @ self._emap).astype(np.float32)
            latent /= np.linalg.norm(latent)
            thumb_path = os.path.join(self.data_dir, "source_thumb.jpg")
            thumb = b""
            if os.path.isfile(thumb_path):
                with open(thumb_path, "rb") as fh:
                    thumb = fh.read()
            score, label = 1.0, ""
            meta_path = os.path.join(self.data_dir, "source_meta.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                    score = float(meta.get("score", 1.0))
                    label = str(meta.get("label", ""))
                except Exception:
                    pass
            with self._lock:
                self._source = SourceFace(emb, latent, thumb, score, label)
            print("[engine] restored saved source face", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[engine] could not restore source: {exc}", flush=True)

    def _reset_frame_state(self) -> None:
        self._bbox = None
        self._kps = None
        self._since_det = 999
        self._track_tmpl = None
        self._track_rect = None
        self._track_ref_kps = None
        self._track_ref_bbox = None
        self._track_ref_dx = 0.0
        self._track_ref_dy = 0.0
        self._last_preview_at = 0.0
        self._raw_sig = None
        self._last_jpeg = None
        self._last_meta = None
        self._proc_ema = 0.0
        with self._shared_lock:
            self._frame_epoch += 1
            self._latest_raw = None
            self._det_result = None
            self._det_requested = True
            self._next_det_due = 0.0
            self._det_finish_time = 0.0
            self._last_det_seq = -1
            self._last_consumed_det_seq = -1
            self._frame_seq = 0
            self._cum_dx = 0.0
            self._cum_dy = 0.0
            self._cum_history = []

    # ---------------------------------------------------------------- tracking
    def _roi_for_bbox(self, bbox: np.ndarray, shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
        h, w = shape[0], shape[1]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        side = max(x2 - x1, y2 - y1) * 1.5
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        rx1 = int(round(cx - side * 0.5))
        ry1 = int(round(cy - side * 0.5))
        rx2 = int(round(cx + side * 0.5))
        ry2 = int(round(cy + side * 0.5))
        rx1 = max(0, min(w - 8, rx1))
        ry1 = max(0, min(h - 8, ry1))
        rx2 = max(rx1 + 8, min(w, rx2))
        ry2 = max(ry1 + 8, min(h, ry2))
        return rx1, ry1, rx2, ry2

    def _frame_gray_half(self, frame: np.ndarray) -> np.ndarray:
        """Half-resolution grayscale of the whole frame, computed once per
        frame. Tracking crops, phase correlation and the idle-skip signature
        all work from this single small image instead of converting/resizing
        the BGR frame several times per frame."""
        h, w = frame.shape[0], frame.shape[1]
        small = cv2.resize(
            frame, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA
        )
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _roi_gray(
        self,
        frame: np.ndarray,
        rect: Tuple[int, int, int, int],
        gray_half: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        h, w = frame.shape[0], frame.shape[1]
        x1, y1, x2, y2 = rect
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 - x1 < 8 or y2 - y1 < 8:
            return None
        if gray_half is not None:
            gh, gw = gray_half.shape[0], gray_half.shape[1]
            hx1, hy1 = x1 >> 1, y1 >> 1
            hx2, hy2 = min(gw, max(hx1 + 4, (x2 + 1) >> 1)), min(gh, max(hy1 + 4, (y2 + 1) >> 1))
            if hx1 < 0 or hy1 < 0 or hx2 > gw or hy2 > gh or hx2 - hx1 < 4 or hy2 - hy1 < 4:
                return None
            crop = gray_half[hy1:hy2, hx1:hx2]
            return cv2.resize(
                crop, (TRACK_TEMPLATE_SIZE, TRACK_TEMPLATE_SIZE), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (TRACK_TEMPLATE_SIZE, TRACK_TEMPLATE_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _refresh_track_ref(self, frame: np.ndarray, gray_half: Optional[np.ndarray] = None) -> None:
        if self._bbox is None or self._kps is None:
            self._track_tmpl = None
            self._track_rect = None
            self._track_ref_kps = None
            self._track_ref_bbox = None
            return
        rect = self._roi_for_bbox(self._bbox, frame.shape)
        tmpl = self._roi_gray(frame, rect, gray_half)
        if tmpl is None:
            self._track_tmpl = None
            self._track_rect = None
            self._track_ref_kps = None
            self._track_ref_bbox = None
            return
        self._track_rect = rect
        self._track_tmpl = tmpl
        self._track_ref_kps = self._kps.copy()
        self._track_ref_bbox = self._bbox.copy()
        self._track_ref_dx = self._cum_dx
        self._track_ref_dy = self._cum_dy

    def _track_shift(self, frame: np.ndarray, gray_half: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        if self._track_tmpl is None or self._track_rect is None:
            return 0.0, 0.0, 0.0
        cur = self._roi_gray(frame, self._track_rect, gray_half)
        if cur is None:
            return 0.0, 0.0, 0.0
        try:
            (dx, dy), resp = cv2.phaseCorrelate(self._track_tmpl, cur, self._hann)
        except cv2.error:
            return 0.0, 0.0, 0.0
        x1, y1, x2, y2 = self._track_rect
        sx = (x2 - x1) / float(TRACK_TEMPLATE_SIZE)
        sy = (y2 - y1) / float(TRACK_TEMPLATE_SIZE)
        return float(dx) * sx, float(dy) * sy, float(resp)

    # ------------------------------------------------------- face detection
    def _enhance_for_detection(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (detector input image, mean luma). In low light a cheap
        LAB-CLAHE pass restores local contrast so dark/far faces are not lost;
        geometry is unchanged so landmarks stay valid for the original frame."""
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        if mean >= DET_LOW_LIGHT_LUMA or self._clahe is None:
            return frame, mean
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        out = cv2.cvtColor(cv2.merge((self._clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        return out, mean

    def _refine_landmarks(
        self, img: np.ndarray, bbox: np.ndarray, kps: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Second-stage SCRFD pass on a square crop around the picked face.
        The crop feeds the face to the detector with ~2.5x more pixels, which
        sharpens all 5 alignment landmarks; rejected results keep the coarse
        landmarks so refinement can never make a frame worse."""
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1) * DET_REFINE_EXPAND
        if not np.isfinite(side) or side < 8.0:
            return bbox, kps
        rx1 = int(round(cx - side * 0.5))
        ry1 = int(round(cy - side * 0.5))
        rx2 = int(round(cx + side * 0.5))
        ry2 = int(round(cy + side * 0.5))
        pad_l, pad_t = max(0, -rx1), max(0, -ry1)
        pad_r, pad_b = max(0, rx2 - w), max(0, ry2 - h)
        cx1, cy1 = max(0, rx1), max(0, ry1)
        cx2, cy2 = min(w, rx2), min(h, ry2)
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            return bbox, kps
        crop = img[cy1:cy2, cx1:cx2]
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        dd, kk = self._detector.detect(
            crop,
            (DET_REFINE_SIZE, DET_REFINE_SIZE),
            det_thresh=max(DET_REFINE_THRESH, self.det_thresh),
        )
        if dd.shape[0] == 0 or kk.shape[0] == 0:
            return bbox, kps
        dd = dd.copy()
        kk = kk.copy()
        dd[:, [0, 2]] += rx1
        dd[:, [1, 3]] += ry1
        kk[:, :, 0] += rx1
        kk[:, :, 1] += ry1
        ov = [_box_iou(bbox, dd[j, :4]) for j in range(dd.shape[0])]
        j = int(np.argmax(ov))
        if ov[j] < DET_REFINE_MIN_IOU:
            return bbox, kps
        rb = dd[j, :4].astype(np.float32)
        rk = kk[j].astype(np.float32)
        if not (np.all(np.isfinite(rb)) and np.all(np.isfinite(rk))):
            return bbox, kps
        return rb, rk

    def _detect_face(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """One full detection step: aspect-matched input → SCRFD → pick face →
        landmark refine. Caller must hold ``self._det_lock``. Returns
        (bbox, kps, elapsed_ms); bbox/kps are None when no face is found."""
        td = time.perf_counter()
        det_img, _mean = self._enhance_for_detection(frame)
        shape = adaptive_det_size(det_img.shape[1], det_img.shape[0], self.det_size)
        dets, kpss = self._detector.detect(det_img, shape, det_thresh=self.det_thresh)
        pick = self._pick_face(dets, kpss, det_img.shape)
        if pick is None:
            return None, None, (time.perf_counter() - td) * 1000.0
        bbox, kps = self._refine_landmarks(det_img, pick[0], pick[1])
        return bbox, kps, (time.perf_counter() - td) * 1000.0

    def _pick_face(self, dets: np.ndarray, kpss: np.ndarray, shape: Tuple[int, ...]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if dets.shape[0] == 0 or kpss.shape[0] == 0:
            return None
        h, w = shape[0], shape[1]
        frame_area = float(h * w)
        bw = dets[:, 2] - dets[:, 0]
        bh = dets[:, 3] - dets[:, 1]
        cx = (dets[:, 0] + dets[:, 2]) * 0.5
        cy = (dets[:, 1] + dets[:, 3]) * 0.5
        area = bw * bh
        score = np.clip(dets[:, 4], 0.0, 1.0)
        # Ignore tiny background faces; mildly prefer the nearest/largest face,
        # weighted by detector confidence so a weak low-score candidate never
        # beats a slightly smaller confident face. Weak candidates also need a
        # slightly larger area (keeps the low threshold safe against noise).
        dist = np.sqrt(((cx - w * 0.5) / (w * 0.5)) ** 2 + ((cy - h * 0.5) / (h * 0.5)) ** 2)
        conf = 0.35 + 0.65 * np.clip((score - 0.25) / 0.55, 0.0, 1.0)
        value = area * (1.0 - 0.25 * np.minimum(dist, 1.0)) * conf
        weak = score < 0.45
        invalid = (area < frame_area * 0.004) | (bw < 24) | (bh < 24) | (weak & (area < frame_area * 0.006))
        value[invalid] = -1.0
        idx = int(np.argmax(value))
        if value[idx] <= 0:
            return None
        return dets[idx, :4].astype(np.float32), kpss[idx].astype(np.float32)

    # ------------------------------------------------------------------ swap
    def _swap_into(self, frame: np.ndarray, src: SourceFace) -> None:
        aimg, M = norm_crop2(frame, self._kps, self._swap_size)
        bgr_fake = self._infer_swap(aimg, src)
        fast_paste_back(frame, bgr_fake, M)

    def _raw_signature(self, frame: np.ndarray, gray_half: Optional[np.ndarray] = None) -> np.ndarray:
        if gray_half is None:
            small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.resize(gray_half, (32, 18), interpolation=cv2.INTER_AREA)
        return gray.astype(np.int16)

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise EngineError("encode JPEG failed")
        return buf.tobytes()

    def _sync_too_slow(self, opts: ProcessOptions) -> bool:
        """High-refresh presets (>= ASYNC_TARGET_FPS) need the async worker
        unless the user forced --swap-mode sync."""
        if self.swap_mode_pref != "auto":
            return False
        return float(opts.target_fps or 0.0) >= ASYNC_TARGET_FPS

    def _enable_async(self) -> None:
        """Switch a sync-mode engine to async for the rest of the run (called
        under self._lock). Keeps the current landmarks for tracking and asks
        the worker for a fresh detection; the first swap result arrives one
        inference later."""
        self._async_mode = True
        self._last_preview_at = 0.0
        self._invalidate_async()
        with self._shared_lock:
            self._det_result = None
            self._det_requested = True
        if self._worker is None:
            self._worker_stop = False
            self._worker = threading.Thread(target=self._worker_loop, name="dlc-web-swap", daemon=True)
            self._worker.start()
        print("[engine] high-fps preset: switched to async swap mode", flush=True)

    def process(self, frame: np.ndarray, opts: Optional[ProcessOptions] = None) -> Tuple[bytes, Dict[str, Any]]:
        """Process one BGR frame. Returns (jpeg_bytes, meta). Serialised."""
        opts = opts or ProcessOptions()
        with self._lock:
            if not self._ready:
                raise EngineError("โมเดลยังโหลดไม่เสร็จ")
            t0 = time.perf_counter()
            quality = int(max(20, min(95, opts.quality)))
            src = self._source
            if src is None:
                jpeg = self._encode_jpeg(frame, quality)
                return jpeg, {
                    "face": False, "swapped": False, "det": False, "tracked": False,
                    "skipped": False, "proc_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "det_ms": 0.0, "swap_ms": 0.0, "swap_age_ms": 0.0,
                    "async": self._async_mode, "interval": 0, "source": False,
                }

            gray_half = self._frame_gray_half(frame)
            raw_sig = self._raw_signature(frame, gray_half) if opts.idle_skip else None
            if (
                opts.idle_skip
                and raw_sig is not None
                and self._raw_sig is not None
                and self._last_jpeg is not None
                and self._last_meta is not None
            ):
                lm = self._last_meta
                # Only reuse the cached frame when it is already the finished
                # picture (plain mirror, swapped face pasted in, or a completed
                # detection that found no face). Otherwise a perfectly still
                # scene would freeze on an early un-swapped frame and never
                # let the worker deliver its detection / swap result.
                if (not lm.get("source")) or lm.get("swapped"):
                    finished = True
                elif not lm.get("face"):
                    with self._shared_lock:
                        finished = (
                            self._kps is None
                            and not self._det_requested
                            and self._det_result is None
                            and self._det_finish_time > 0.0
                        )
                else:
                    finished = False
                if finished and float(np.mean(np.abs(raw_sig - self._raw_sig))) < IDLE_SKIP_THRESHOLD:
                    meta = dict(self._last_meta)
                    meta["skipped"] = True
                    meta["proc_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._stats["frames"] += 1
                    self._stats["skipped"] += 1
                    return self._last_jpeg, meta

            if not self._async_mode and self._sync_too_slow(opts):
                self._enable_async()
            if self._async_mode:
                jpeg, meta = self._process_async(frame, src, opts, quality, gray_half)
            else:
                jpeg, meta = self._process_sync(frame, src, opts, quality, gray_half)

            proc_ms = (time.perf_counter() - t0) * 1000.0
            self._proc_ema = proc_ms if self._proc_ema == 0 else (0.85 * self._proc_ema + 0.15 * proc_ms)
            meta["proc_ms"] = round(proc_ms, 2)
            self._stats["frames"] += 1
            if opts.idle_skip:
                self._raw_sig = raw_sig
                self._last_jpeg = jpeg
                self._last_meta = meta
            else:
                self._raw_sig = None
                self._last_jpeg = None
                self._last_meta = None
            return jpeg, meta

    # ---- frame-synchronous path (fast hardware: swap fits in a frame) -----
    def _process_sync(
        self, frame: np.ndarray, src: SourceFace, opts: ProcessOptions, quality: int,
        gray_half: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        interval = (
            max(1, min(8, int(opts.detect_interval)))
            if opts.detect_interval and opts.detect_interval > 0
            else self._auto_interval
        )
        need_det = self._kps is None or self._since_det >= interval
        det_ran = False
        tracked = False
        det_ms = 0.0
        swap_ms = 0.0

        if need_det:
            td = time.perf_counter()
            with self._det_lock:
                bbox, kps, _fdms = self._detect_face(frame)
            det_ms = (time.perf_counter() - td) * 1000.0
            if bbox is not None and kps is not None:
                self._bbox, self._kps = bbox, kps
                self._refresh_track_ref(frame, gray_half)
            else:
                self._bbox = None
                self._kps = None
                self._track_tmpl = None
                self._track_rect = None
                self._track_ref_kps = None
                self._track_ref_bbox = None
            self._since_det = 0
            det_ran = True
            self._det_ema = det_ms if self._det_ema is None else (0.8 * self._det_ema + 0.2 * det_ms)
            self._auto_interval = int(max(1, min(AUTO_DETECT_INTERVAL_MAX, math.ceil(self._det_ema / AUTO_DETECT_BUDGET_MS))))
            self._stats["detections"] += 1
        else:
            self._since_det += 1
            if self._kps is not None and self._track_tmpl is not None:
                dx, dy, resp = self._track_shift(frame, gray_half)
                if resp >= TRACK_MIN_RESPONSE:
                    shift = np.array([dx, dy], dtype=np.float32)
                    base_kps = self._track_ref_kps if self._track_ref_kps is not None else self._kps
                    base_bbox = self._track_ref_bbox if self._track_ref_bbox is not None else self._bbox
                    self._kps = base_kps + shift
                    self._bbox = base_bbox + np.array([dx, dy, dx, dy], dtype=np.float32)
                    # Sync mode re-anchors the template every tracked frame.
                    self._refresh_track_ref(frame, gray_half)
                    tracked = True
                else:
                    # Tracking lost confidence: re-detect on the next frame.
                    self._track_tmpl = None
                    self._since_det = interval

        swapped = False
        if self._kps is not None:
            ts = time.perf_counter()
            self._swap_into(frame, src)
            swap_ms = (time.perf_counter() - ts) * 1000.0
            self._swap_ema_ms = swap_ms if self._swap_ema_ms == 0 else (0.8 * self._swap_ema_ms + 0.2 * swap_ms)
            swapped = True
            self._stats["swaps"] += 1

        jpeg = self._encode_jpeg(frame, quality)
        meta = {
            "face": self._kps is not None,
            "swapped": swapped,
            "det": det_ran,
            "tracked": tracked,
            "skipped": False,
            "det_ms": round(det_ms, 2),
            "swap_ms": round(swap_ms, 2),
            "swap_age_ms": 0.0,
            "async": False,
            "interval": int(interval),
            "source": True,
        }
        return jpeg, meta

    # ---- async path (slow device: preview at camera rate, model refreshes) --
    def _process_async(
        self, frame: np.ndarray, src: SourceFace, opts: ProcessOptions, quality: int,
        gray_half: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        if gray_half is None:
            gray_half = self._frame_gray_half(frame)
        now = time.perf_counter()
        if self._last_preview_at > 0.0 and now - self._last_preview_at > 1.5:
            # Resuming after an idle gap (new session/tab or long pause): drop
            # the cached swap texture from the previous session so the first
            # frames never show a stale face, and ask for a fresh detection
            # instead of trusting the old tracking template.
            self._invalidate_async()
            self._track_tmpl = None
            self._cum_history.clear()
            with self._shared_lock:
                self._det_result = None
                self._det_requested = True
        self._last_preview_at = now
        seq = self._frame_seq + 1
        self._frame_seq = seq
        epoch = self._frame_epoch
        with self._shared_lock:
            self._latest_raw = (epoch, seq, frame.copy())

        # 1) consume a detection result from the worker, if any
        det_ran = False
        det_ms = 0.0
        with self._shared_lock:
            res = self._det_result
            if res is not None:
                self._det_result = None
        if res is not None and res[0] == epoch and res[1] > self._last_consumed_det_seq:
            _e, dseq, found, dbbox, dkps, dms, _fin = res
            self._last_consumed_det_seq = dseq
            det_ran = True
            det_ms = dms
            self._det_ema = dms if self._det_ema is None else (0.8 * self._det_ema + 0.2 * dms)
            self._stats["detections"] += 1
            if found and dbbox is not None and dkps is not None:
                # The detection ran on an older frame (dseq). Translate the
                # detected landmarks by the tracking motion accumulated since.
                cx, cy = self._cum_at(dseq)
                sx, sy = self._cum_dx - cx, self._cum_dy - cy
                self._kps = dkps + np.array([sx, sy], dtype=np.float32)
                self._bbox = dbbox + np.array([sx, sy, sx, sy], dtype=np.float32)
                self._refresh_track_ref(frame, gray_half)
            else:
                self._bbox = None
                self._kps = None
                self._track_tmpl = None
                self._track_rect = None
                self._track_ref_kps = None
                self._track_ref_bbox = None
                self._invalidate_async()

        # 2) sub-millisecond motion tracking (phase correlation against the
        #    reference template captured at the last detection; one ROI pass)
        tracked = False
        if self._kps is not None and self._track_tmpl is not None and self._track_ref_kps is not None:
            dx, dy, resp = self._track_shift(frame, gray_half)
            if resp >= TRACK_MIN_RESPONSE:
                self._cum_dx = self._track_ref_dx + dx
                self._cum_dy = self._track_ref_dy + dy
                self._kps = self._track_ref_kps + np.array([dx, dy], dtype=np.float32)
                self._bbox = self._track_ref_bbox + np.array([dx, dy, dx, dy], dtype=np.float32)
                tracked = True
            else:
                # Lost the face motion: ask the worker for a fresh detection.
                self._track_tmpl = None
                with self._shared_lock:
                    self._det_requested = True
        self._cum_history.append((seq, self._cum_dx, self._cum_dy))
        if len(self._cum_history) > 240:
            del self._cum_history[:-240]

        # 3) schedule / request detections
        det_est = self._det_ema if self._det_ema is not None else 35.0
        if opts.detect_period_ms and opts.detect_period_ms > 0:
            self._det_period_s = max(0.12, min(2.0, opts.detect_period_ms / 1000.0))
        else:
            self._det_period_s = max(0.30, min(0.85, det_est * 0.012))
        if self._kps is None:
            with self._shared_lock:
                since_finish = now - self._det_finish_time
                if since_finish >= 0.12:
                    self._det_requested = True

        # 4) paste the freshest swapped texture using the CURRENT alignment
        swapped = False
        swap_age_ms = 0.0
        if self._kps is not None:
            self._swap_min_period_s = (1.0 / opts.swap_fps) if opts.swap_fps and opts.swap_fps > 0 else 0.0
            aimg, M = norm_crop2(frame, self._kps, self._swap_size)
            self._submit_job(aimg, src)
            with self._result_lock:
                sres = self._swap_result
                gen = self._generation
            if sres is not None and sres[0] == gen:
                fast_paste_back(frame, sres[1], M, sres[3])
                swapped = True
                swap_age_ms = (time.perf_counter() - sres[2]) * 1000.0
                self._stats["swaps"] += 1

        jpeg = self._encode_jpeg(frame, quality)
        meta = {
            "face": self._kps is not None,
            "swapped": swapped,
            "det": det_ran,
            "tracked": tracked,
            "skipped": False,
            "det_ms": round(det_ms, 2),
            "swap_ms": round(self._swap_ema_ms, 2),
            "swap_age_ms": round(swap_age_ms, 1),
            "async": True,
            "interval": int(round(self._det_period_s * 1000)),
            "source": True,
        }
        return jpeg, meta


# --------------------------------------------------------------------------
# JPEG payload framing: [4-byte BE meta length][meta JSON utf8][jpeg bytes]
# --------------------------------------------------------------------------

def pack_packet(meta: Dict[str, Any], jpeg: bytes) -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return len(meta_bytes).to_bytes(4, "big") + meta_bytes + jpeg


if __name__ == "__main__":
    # Tiny CLI benchmark: python webapp/engine.py <source.jpg> [frames]
    src_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SAMPLES_DIR, "sample1.jpg")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    threads = int(os.environ.get("BENCH_THREADS", "4"))
    det_size = int(os.environ.get("BENCH_DET", "320"))
    eng = FaceSwapEngine(threads=threads, det_size=det_size)
    if not eng.load():
        raise SystemExit(eng.error)
    with open(src_path, "rb") as fh:
        res = eng.set_source_from_bytes(fh.read(), persist=False)
    print("source score:", res["score"])
    img_path = os.environ.get("BENCH_TARGET")
    if img_path:
        frame = cv2.imread(img_path)
    else:
        frame = cv2.imread(src_path)
    frame = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
    pace = float(os.environ.get("BENCH_SLEEP", "0.03"))
    if eng._async_mode:
        n = max(n, 90)
    # warm
    for _ in range(4):
        eng.process(frame.copy(), ProcessOptions(quality=65))
        time.sleep(pace)
    for interval in ((0, 2, 4) if eng._async_mode else (0, 1, 2, 3)):
        # let the worker settle between runs
        for _ in range(30):
            eng.process(frame.copy(), ProcessOptions(quality=65, detect_interval=interval))
            time.sleep(pace)
        times = []
        faces = 0
        swapped_n = 0
        last_meta = {}
        t_run = time.perf_counter()
        for _ in range(n):
            f = frame.copy()
            t = time.perf_counter()
            jpeg, meta = eng.process(
                f, ProcessOptions(quality=65, detect_interval=interval, detect_period_ms=(interval * 150 if eng._async_mode and interval else 0))
            )
            times.append((time.perf_counter() - t) * 1000)
            faces += 1 if meta["face"] else 0
            swapped_n += 1 if meta["swapped"] else 0
            last_meta = meta
            time.sleep(pace)
        elapsed = time.perf_counter() - t_run
        times.sort()
        avg = sum(times) / len(times)
        print(
            f"interval={interval or 'auto'} | proc avg={avg:5.1f}ms p50={times[len(times)//2]:5.1f}ms "
            f"p95={times[int(len(times)*0.95)]:5.1f}ms | paced={n/elapsed:5.1f} fps | face={faces}/{n} swapped={swapped_n}/{n} "
            f"| mode={'async' if eng._async_mode else 'sync'} det_ema={eng._det_ema or 0:.1f}ms swap_ema={eng._swap_ema_ms:.1f}ms "
            f"| last={ {k: last_meta.get(k) for k in ('face','swapped','det','tracked','swap_age_ms','interval')} }"
        )

"""In-between frame synthesis on planar YUV frames.

Engines:
  flow  - (default) bidirectional DIS optical flow, Super-SloMo style flow approximation for an
          arbitrary phase t, occlusion-aware blending via forward/backward consistency.
          Exact phase, no quantisation, runs entirely in-process.
  mci   - FFmpeg minterpolate, phases quantised to 1/Q.
  blend - plain cross-fade (baseline, for comparison only).
"""

from __future__ import annotations

import subprocess

import cv2
import numpy as np

from .metrics import dense_flow, warp
from .video import FFMPEG, YUVFrame

FLOW_MAX_WIDTH = 960
_GRIDS: dict = {}


def _grid(h, w):
    key = (h, w)
    if key not in _GRIDS:
        _GRIDS[key] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return _GRIDS[key]


def _luma8(y: np.ndarray) -> np.ndarray:
    return (y >> 2).astype(np.uint8) if y.dtype == np.uint16 else y


def _resize_flow(f: np.ndarray, w: int, h: int) -> np.ndarray:
    sx, sy = w / f.shape[1], h / f.shape[0]
    out = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    out[..., 0] *= sx
    out[..., 1] *= sy
    return out


def _remap(plane: np.ndarray, flow: np.ndarray) -> np.ndarray:
    gx, gy = _grid(*plane.shape)
    return cv2.remap(plane, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _fb_error(f01: np.ndarray, f10: np.ndarray) -> np.ndarray:
    back = warp(f10, f01)
    return np.hypot(f01[..., 0] + back[..., 0], f01[..., 1] + back[..., 1])


def interpolate_flow(A: YUVFrame, B: YUVFrame, phases: list[float], sigma: float = 1.5) -> list[YUVFrame]:
    H, W = A.y.shape
    s = min(1.0, FLOW_MAX_WIDTH / W)
    sw, sh = max(32, int(round(W * s)) & ~1), max(32, int(round(H * s)) & ~1)
    a = cv2.resize(_luma8(A.y), (sw, sh), interpolation=cv2.INTER_AREA)
    b = cv2.resize(_luma8(B.y), (sw, sh), interpolation=cv2.INTER_AREA)
    f01 = dense_flow(a, b)
    f10 = dense_flow(b, a)
    err_a = _fb_error(f01, f10)   # A pixels whose motion is not confirmed by the reverse flow
    err_b = _fb_error(f10, f01)
    cw, ch = A.u.shape[1], A.u.shape[0]
    maxv = 1023.0 if A.y.dtype == np.uint16 else 255.0

    out = []
    for t in phases:
        ft0 = -(1 - t) * t * f01 + t * t * f10
        ft1 = (1 - t) ** 2 * f01 - t * (1 - t) * f10
        ea = warp(err_a, ft0)
        eb = warp(err_b, ft1)
        w0 = (1 - t) * np.exp(-ea / sigma) + 1e-4
        w1 = t * np.exp(-eb / sigma) + 1e-4
        wsum = w0 + w1
        w0, w1 = w0 / wsum, w1 / wsum

        planes = []
        for pa, pb, (pw, ph) in ((A.y, B.y, (W, H)), (A.u, B.u, (cw, ch)), (A.v, B.v, (cw, ch))):
            t0 = _resize_flow(ft0, pw, ph)
            t1 = _resize_flow(ft1, pw, ph)
            ww0 = cv2.resize(w0, (pw, ph), interpolation=cv2.INTER_LINEAR)
            ww1 = 1.0 - ww0
            m = _remap(pa, t0) * ww0 + _remap(pb, t1) * ww1
            planes.append(np.clip(np.rint(m), 0, maxv).astype(pa.dtype))
        out.append(YUVFrame(*planes))
    return out


def interpolate_blend(A: YUVFrame, B: YUVFrame, phases: list[float]) -> list[YUVFrame]:
    out = []
    for t in phases:
        planes = [np.rint(pa.astype(np.float32) * (1 - t) + pb.astype(np.float32) * t).astype(pa.dtype)
                  for pa, pb in ((A.y, B.y), (A.u, B.u), (A.v, B.v))]
        out.append(YUVFrame(*planes))
    return out


def _pick_q(phases: list[float]) -> int:
    if len(phases) == 1 and abs(phases[0] - 0.5) <= 0.04:
        return 2
    best_q, best_err = 2, float("inf")
    for q in range(2, 13):
        err = max(abs(min(q - 1, max(1, round(p * q))) / q - p) for p in phases)
        if err < best_err - 1e-4:
            best_q, best_err = q, err
        if err <= 0.025:
            break
    return best_q


def interpolate_mci(A: YUVFrame, B: YUVFrame, phases: list[float]) -> list[YUVFrame]:
    """Feed [A, B, B] at 1 fps and ask minterpolate for Q fps."""
    H, W = A.y.shape
    q = _pick_q(phases)
    search = min(96, max(48, round(W / 20)))
    pix = "yuv420p10le" if A.y.dtype == np.uint16 else "yuv420p"
    vf = f"minterpolate=fps={q}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:search_param={search}:scd=none"
    data = A.tobytes() + B.tobytes() + B.tobytes()
    res = subprocess.run([FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{W}x{H}",
                          "-r", "1", "-i", "pipe:0", "-vf", vf, "-f", "rawvideo", "-pix_fmt", pix, "pipe:1"],
                         input=data, capture_output=True, check=True)
    fb = len(A.tobytes())
    produced = len(res.stdout) // fb
    out = []
    for p in phases:
        idx = min(q - 1, max(1, round(p * q)))
        if idx < produced:
            raw = np.frombuffer(res.stdout[idx * fb:(idx + 1) * fb], A.y.dtype)
            ny, nc = A.y.size, A.u.size
            out.append(YUVFrame(raw[:ny].reshape(A.y.shape), raw[ny:ny + nc].reshape(A.u.shape),
                                raw[ny + nc:].reshape(A.v.shape)))
        else:
            out.extend(interpolate_blend(A, B, [p]))
    return out


ENGINES = {"flow": interpolate_flow, "mci": interpolate_mci, "blend": interpolate_blend}

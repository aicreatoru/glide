"""Per-frame measurements: luma difference, color distance, dense optical flow stats, flatness.

Motion is measured with OpenCV's DIS dense optical flow, summarised on a 16px-block / 24px-grid
layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ANALYSIS_WIDTH = 480
BAD_BLOCK_MAD = 14.0
BLOCK, GRID, MARGIN = 16, 24, 16


@dataclass
class FlowStats:
    step: float = 0.0          # 0.5 * (median + p90) of block motion magnitude (px @ 480 wide)
    residual: float = 0.0      # mean block MAD after motion compensation
    motion_p95: float = 0.0
    residual_p95: float = 0.0
    bad_fraction: float = 0.0  # textured blocks that still don't match (occlusion / blur)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(np.uint16) for i in range(3))
    return ((r * 54 + g * 183 + b * 19) >> 8).astype(np.uint8)


def hsv_hist(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256]).ravel()
    s = h.sum()
    return h / s if s > 0 else h


def bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    bc = float(np.sqrt(a * b).sum())
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def flatness(gray: np.ndarray) -> float:
    """Fraction of flat pixels (|gx|+|gy| <= 1, stride 2): high for flat-shaded / drawn art."""
    g = gray.astype(np.int16)
    h, w = g.shape
    c, right, down = g[1:h - 1:2, 1:w - 1:2], g[1:h - 1:2, 2:w:2], g[2:h:2, 1:w - 1:2]
    r = min(c.shape[0], right.shape[0], down.shape[0])
    k = min(c.shape[1], right.shape[1], down.shape[1])
    if r == 0 or k == 0:
        return 0.0
    c, right, down = c[:r, :k], right[:r, :k], down[:r, :k]
    return float(((np.abs(right - c) + np.abs(down - c)) <= 1).mean())


_DIS = {}


def dis(preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
    if preset not in _DIS:
        _DIS[preset] = cv2.DISOpticalFlow_create(preset)
    return _DIS[preset]


def dense_flow(a: np.ndarray, b: np.ndarray, preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) -> np.ndarray:
    """Flow F such that a(x) ~ b(x + F(x)). Inputs: uint8 gray."""
    return dis(preset).calc(a, b, None)


def warp(img: np.ndarray, flow: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], interp, borderMode=cv2.BORDER_REFLECT)


def flow_stats(a: np.ndarray, b: np.ndarray) -> FlowStats:
    h, w = a.shape
    if np.abs(a.astype(np.int16) - b).mean() < 0.25:
        return FlowStats(residual=float(np.abs(a.astype(np.int16) - b).mean()))
    flow = dense_flow(a, b)
    wb = warp(b, flow)
    res = np.abs(a.astype(np.float32) - wb.astype(np.float32))
    zero = np.abs(a.astype(np.float32) - b.astype(np.float32))
    mag = np.hypot(flow[..., 0], flow[..., 1])

    cols = (w - 2 * MARGIN - BLOCK) // GRID + 1
    rows = (h - 2 * MARGIN - BLOCK) // GRID + 1
    sx = (w - ((cols - 1) * GRID + BLOCK)) // 2
    sy = (h - ((rows - 1) * GRID + BLOCK)) // 2
    mags, mads, bad, textured = [], [], 0, 0
    af = a.astype(np.float32)
    for ry in range(rows):
        y0 = sy + ry * GRID
        for rx in range(cols):
            x0 = sx + rx * GRID
            sl = (slice(y0, y0 + BLOCK), slice(x0, x0 + BLOCK))
            if zero[sl].mean() < 0.25:
                mags.append(0.0)
                mads.append(float(zero[sl].mean()))
                continue
            fb = flow[sl]
            mags.append(float(np.hypot(np.median(fb[..., 0]), np.median(fb[..., 1]))))
            mad = float(res[sl].mean())
            mads.append(mad)
            if af[sl].std() > 3.0:
                textured += 1
                if mad > BAD_BLOCK_MAD:
                    bad += 1
    mags_a, mads_a = np.array(mags), np.array(mads)
    return FlowStats(
        step=0.5 * (float(np.median(mags_a)) + float(np.percentile(mags_a, 90))),
        residual=float(mads_a.mean()),
        motion_p95=float(np.percentile(mags_a, 95)),
        residual_p95=float(np.percentile(mads_a, 95)),
        bad_fraction=bad / textured if textured else 0.0,
    )


def analysis_size(width: int, height: int) -> tuple[int, int]:
    """Analysis resolution: the long side at most ANALYSIS_WIDTH. Motion limits (Options.max_mix_motion
    and friends) are in analysis pixels, so a portrait clip must be scaled like the same clip in
    landscape; scaling by width alone made 9:16 motion look ~1.8x larger and blocked most fixes."""
    scale = min(1.0, ANALYSIS_WIDTH / max(1, width, height))
    w = max(2, round(width * scale) & ~1)
    h = max(2, round(height * scale) & ~1)
    return w, h


@dataclass
class ClipMetrics:
    diffs: list
    steps: list
    color_diffs: list
    residuals: list
    motion: list
    flatness: list


def measure_clip(path: str, width: int, height: int, progress=None, vf_prefix: str = "") -> ClipMetrics:
    from .video import iter_rgb_small

    w, h = analysis_size(width, height)
    m = ClipMetrics([], [], [], [], [], [])
    prev_g = prev_h = None
    for i, rgb in enumerate(iter_rgb_small(path, w, h, vf_prefix)):
        g = to_gray(rgb)
        hist = hsv_hist(rgb)
        m.flatness.append(flatness(g))
        if prev_g is None:
            m.diffs.append(0.0); m.steps.append(0.0); m.color_diffs.append(0.0)
            m.residuals.append(0.0); m.motion.append(FlowStats())
        else:
            st = flow_stats(prev_g, g)
            m.diffs.append(float(np.abs(prev_g.astype(np.int16) - g).mean()))
            m.steps.append(st.step)
            m.color_diffs.append(bhattacharyya(prev_h, hist))
            m.residuals.append(st.residual)
            m.motion.append(st)
        prev_g, prev_h = g, hist
        if progress and i % 10 == 0:
            progress(i)
    return m

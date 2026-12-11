"""Streams the clip once, copying or synthesising each output frame according to the plan."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .detect import Options, Plan, evaluate, frame_acceptable
from .interp import ENGINES
from .metrics import analysis_size, flow_stats
from .video import ClipInfo, YUVFrame, YUVReader, YUVWriter, fps_filter


def _small_luma(f: YUVFrame, w: int, h: int) -> np.ndarray:
    y = (f.y >> 2).astype(np.uint8) if f.y.dtype == np.uint16 else f.y
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)


def render(info: ClipInfo, plan: Plan, out_path: str, opts: Options, engine: str = "flow",
           crf: int = 14, preset: str = "medium", encoder: str = "libx264",
           ten_bit: bool | None = None, progress=None) -> dict:
    t0 = time.time()
    ten = info.bit_depth >= 10 if ten_bit is None else ten_bit
    interp = ENGINES[engine]
    aw, ah = analysis_size(info.width, info.height)

    last_used: dict[int, int] = {}
    for oi, en in enumerate(plan.entries):
        for src in ((en[1], en[2]) if en[0] == "mix" else (en[1],)):
            last_used[src] = max(last_used.get(src, -1), oi)

    reader = YUVReader(info.path, info.width, info.height, ten, fps_filter(info))
    writer = YUVWriter(info, out_path, ten, crf=crf, preset=preset, encoder=encoder)
    cache: dict[int, YUVFrame] = {}
    next_idx, eof = 0, False
    after_steps: list[float] = []
    prev_small = None
    replaced = rejected = 0

    def decode_to(idx):
        nonlocal next_idx, eof
        while not eof and next_idx <= idx:
            fr = reader.read()
            if fr is None:
                eof = True
                break
            if next_idx in last_used:
                cache[next_idx] = fr
            next_idx += 1

    def emit(fr: YUVFrame, small=None):
        nonlocal prev_small
        small = small if small is not None else _small_luma(fr, aw, ah)
        after_steps.append(flow_stats(prev_small, small).step if prev_small is not None else 0.0)
        prev_small = small
        writer.write(fr)

    try:
        n = len(plan.entries)
        oi = 0
        while oi < n:
            en = plan.entries[oi]
            if en[0] == "mix":
                _, a, b, _ = en
                phases, look = [], oi
                while look < n and plan.entries[look][0] == "mix" and plan.entries[look][1:3] == (a, b):
                    phases.append(plan.entries[look][3])
                    look += 1
                decode_to(max(a, b))
                fa, fb = cache.get(a), cache.get(b)
                if fa is not None and fb is not None:
                    frames = interp(fa, fb, phases)
                    ga, gb = _small_luma(fa, aw, ah), _small_luma(fb, aw, ah)
                    ab = flow_stats(ga, gb)
                    for ph, fr in zip(phases, frames):
                        gm = _small_luma(fr, aw, ah)
                        if frame_acceptable(ab, flow_stats(ga, gm), flow_stats(gm, gb), opts):
                            emit(fr, gm); replaced += 1
                        else:
                            emit(fa if ph < 0.5 else fb, ga if ph < 0.5 else gb); rejected += 1
                else:
                    for _ in phases:
                        emit(fa if fa is not None else fb)
                for k in [k for k in cache if last_used.get(k, -1) <= look - 1]:
                    del cache[k]
                oi = look
            else:
                decode_to(en[1])
                fr = cache.get(en[1])
                if fr is not None:
                    emit(fr)
                for k in [k for k in cache if last_used.get(k, -1) <= oi]:
                    del cache[k]
                oi += 1
            if progress:
                progress(oi, n, replaced, rejected)
    finally:
        reader.close()
    writer.close()

    ver = evaluate(plan.shots, after_steps, opts)
    return {
        "output": out_path,
        "engine": engine,
        "interpolated": replaced,
        "rejected_by_post_gate": rejected,
        "hitches_before": len(plan.hitch_frames),
        **ver,
        "render_seconds": round(time.time() - t0, 2),
        "after_steps": after_steps,
    }

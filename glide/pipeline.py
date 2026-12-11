"""One call that takes a video file to a smoothed copy, shared by the CLI and the web app."""

from __future__ import annotations

import functools
import os
import subprocess
import time
from typing import Callable

from .detect import Options, build_plan
from .metrics import measure_clip
from .output import ENCODERS
from .render import render
from .video import FFMPEG, fps_filter, probe

# on_progress(stage, fraction 0..1 over the whole job, detail text)
ProgressFn = Callable[[str, float, str], None]


@functools.lru_cache(maxsize=1)
def available_encoders() -> frozenset:
    """Which of ENCODERS this FFmpeg build has (H.265 and NVENC are missing from some builds)."""
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True,
                             timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset({"libx264"})
    names = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1}
    return frozenset(e for e in ENCODERS if e in names)


ANALYSE_SHARE = 0.45  # share of the progress bar used by the analysis pass


def smooth_file(input_path: str, output_path: str, *, crf: int = 16, preset: str = "medium",
                encoder: str = "libx264", period: int | None = None,
                on_progress: ProgressFn | None = None) -> dict:
    """Analyse the clip's motion cadence and, if it is uneven, write a smoothed copy.

    Returns a summary dict. ``status`` is ``"smoothed"`` (output written) or ``"even"``
    (motion was already even; nothing written).
    """
    t0 = time.time()
    report = on_progress or (lambda *_: None)
    info = probe(input_path)
    total = max(1, info.frame_count)
    report("analysing", 0.0, "Measuring motion")

    def on_frame(i: int):
        report("analysing", ANALYSE_SHARE * min(1.0, i / total), f"Measuring motion ({i}/{total} frames)")

    m = measure_clip(input_path, info.width, info.height, progress=on_frame, vf_prefix=fps_filter(info))
    opts = Options()
    plan = build_plan(m, opts, force_period=period)
    summary = plan.summary()
    base = {
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "frames": len(m.steps),
        "duration": round(len(m.steps) / info.fps, 2) if info.fps else None,
        "cuts": summary["cuts"],
        "hitches_before": summary["hitches"],
    }
    if not plan.targets:
        report("done", 1.0, "Motion is already even")
        return {**base, "status": "even", "rebuilt": 0, "seconds": round(time.time() - t0, 1)}

    report("rendering", ANALYSE_SHARE, "Rebuilding off-beat frames")

    def on_render(i: int, n: int, replaced: int, _rejected: int):
        frac = ANALYSE_SHARE + (1 - ANALYSE_SHARE) * (i / max(1, n))
        report("rendering", min(0.999, frac), f"Rebuilding off-beat frames ({replaced} so far)")

    res = render(info, plan, output_path, opts, engine="flow", crf=crf, preset=preset,
                 encoder=encoder, progress=on_render)
    if res["interpolated"] == 0:
        report("done", 1.0, "Motion is already even")
        return {**base, "status": "even", "rebuilt": 0, "seconds": round(time.time() - t0, 1)}

    jb, ja = res["jitter_before"], res["jitter_after"]
    report("done", 1.0, "Done")
    return {
        **base,
        "status": "smoothed",
        "crf": crf,
        "encoder": encoder,
        "bytes": os.path.getsize(output_path),
        "rebuilt": res["interpolated"],
        "hitches_after": res["hitches_after"],
        "jitter_before": round(jb, 4),
        "jitter_after": round(ja, 4),
        "jitter_reduction": round(100 * (1 - ja / jb)) if jb > 0 else 0,
        "seconds": round(time.time() - t0, 1),
    }

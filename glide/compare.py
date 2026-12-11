"""Builds a shareable before/after video: the original and the smoothed clip side by side,
labelled, with the AICreatorU logo and "Smoothed with Glide · aicreatoru.com" in a footer bar."""

from __future__ import annotations

import os
import re
import subprocess
from typing import Callable

from .video import FFMPEG, fps_filter, probe

LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "aicreatoru-logo.png")
MAX_PANEL_W = 960  # each half is scaled down to at most this width
GAP = 8
BG = "0x0a0b0f"
ORANGE = "0xfea822"

FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _font() -> str | None:
    env = os.environ.get("GLIDE_FONT")
    for path in ([env] if env else []) + FONT_CANDIDATES:
        if path and os.path.isfile(path):
            return path
    return None


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _esc_path(path: str) -> str:
    """A file path as an ffmpeg filter option value."""
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _text(font: str | None, text: str, x: str, y: str, size: int, color: str = "white", box: bool = False) -> str:
    if not font:
        return ""
    opts = [f"fontfile='{_esc_path(font)}'", f"text='{text}'", f"fontsize={size}", f"fontcolor={color}",
            f"x={x}", f"y={y}"]
    if box:
        opts += ["box=1", "boxcolor=black@0.55", f"boxborderw={max(6, size // 3)}"]
    return ",drawtext=" + ":".join(opts)


def make_comparison(original: str, smoothed: str, out_path: str,
                    on_progress: Callable[[float], None] | None = None) -> str:
    info = probe(original)
    pw = _even(min(info.width, MAX_PANEL_W))
    ph = _even(info.height * pw / info.width)
    bar = _even(min(110, max(56, ph * 0.13)))
    label = max(16, min(38, round(ph * 0.042)))
    foot = max(14, min(30, round(bar * 0.3)))
    logo_h = _even(bar * 0.56)
    font = _font()
    width = 2 * pw + GAP
    # hstack makes new frames that keep the colour matrix and range but lose the primaries and
    # transfer, and the encoder takes those from the frames, so put the source's back at the end.
    tags = [f"{k}={v}" for k, v in (("color_primaries", info.color_primaries),
                                     ("color_trc", info.color_transfer)) if v]
    retag = f",setparams={':'.join(tags)}" if tags else ""

    graph = (
        f"[0:v]{fps_filter(info)}scale={pw}:{ph}:flags=lanczos,setsar=1,format=yuv420p[a];"
        f"[1:v]scale={pw}:{ph}:flags=lanczos,setsar=1,format=yuv420p[b];"
        f"[a]pad={pw + GAP}:{ph}:0:0:color={BG}[a2];"
        f"[a2][b]hstack=inputs=2[s];"
        f"[s]pad={width}:{ph + bar}:0:0:color={BG}"
        + _text(font, "BEFORE", "20", "20", label, box=True)
        + _text(font, "AFTER  ·  GLIDE", f"{pw + GAP + 20}", "20", label, color=ORANGE, box=True)
        + _text(font, "Smoothed with Glide  ·  aicreatoru.com", "w-tw-24", f"{ph}+({bar}-th)/2", foot,
                color="0xd6d9e2")
        + "[c];"
        f"[2:v]scale=-2:{logo_h}:flags=lanczos,format=rgba[logo];"
        f"[c][logo]overlay=24:{ph}+({bar}-{logo_h})/2:format=auto,format=yuv420p{retag}[out]"
    )
    cmd = [FFMPEG, "-hide_banner", "-v", "error", "-y", "-progress", "pipe:1", "-nostats",
           "-i", original, "-i", smoothed, "-i", LOGO,
           "-filter_complex", graph, "-map", "[out]", "-map", "1:a?",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out_path]

    total_us = None
    try:
        frames = max(1, info.frame_count)
        total_us = frames / info.fps * 1e6 if info.fps else None
    except Exception:  # noqa: BLE001
        pass
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        m = re.match(r"out_time_us=(\d+)", line.strip())
        if m and total_us and on_progress:
            on_progress(min(1.0, int(m.group(1)) / total_us))
    err = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"comparison video failed: {err.strip()[-400:]}")
    return out_path

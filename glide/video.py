"""ffprobe / ffmpeg helpers: probing, raw frame decoding, and encoding."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def find_binary(name: str) -> str:
    env = os.environ.get(f"GLIDE_{name.upper()}")
    if env and os.path.exists(env):
        return env
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} not found on PATH (or set GLIDE_{name.upper()})")
    return path


FFMPEG = find_binary("ffmpeg")
FFPROBE = find_binary("ffprobe")


@functools.lru_cache(maxsize=1)
def passthrough() -> list[str]:
    """Decode flags that hand over every frame as-is. FFmpeg 5.1+ calls it -fps_mode; 4.4 (e.g. Ubuntu
    22.04's apt package) only has -vsync, which newer releases are removing."""
    try:
        help_text = subprocess.run([FFMPEG, "-hide_banner", "-h", "long"], capture_output=True, text=True,
                                   timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        help_text = ""
    return ["-fps_mode", "passthrough"] if "fps_mode" in help_text else ["-vsync", "0"]


def _rotation(stream: dict) -> int:
    """Display rotation in degrees (phones store portrait video sideways plus a rotation flag)."""
    for sd in stream.get("side_data_list") or []:
        if isinstance(sd, dict) and isinstance(sd.get("rotation"), (int, float)):
            return int(sd["rotation"]) % 360
    try:
        return int(float((stream.get("tags") or {}).get("rotate", 0))) % 360
    except ValueError:
        return 0


@dataclass
class ClipInfo:
    path: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    frame_count: int
    pix_fmt: str
    bit_depth: int
    codec: str
    bit_rate: int
    has_audio: bool
    audio_codec: str | None
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    color_range: str | None
    vfr: bool = False  # frames are not evenly spaced: decode through an fps filter onto an even grid

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den


# Common frame rates; a measured rate within 1.5% of one of these is snapped to it.
STANDARD_RATES = [Fraction(r) for r in ("12", "15", "24000/1001", "24", "25", "30000/1001", "30", "48", "50",
                                        "60000/1001", "60", "120")]


def _rate(text) -> Fraction | None:
    try:
        r = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return r if 0 < r <= 1000 else None


def _snap(fps: float, tolerance: float = 0.015) -> Fraction:
    best = min(STANDARD_RATES, key=lambda r: abs(float(r) - fps))
    if abs(float(best) - fps) <= tolerance * fps:
        return best
    return Fraction(round(fps * 1000), 1000).limit_denominator(1001)


def _frame_times(path: str) -> list[float]:
    """Presentation times of every video frame, read from the container (no decoding)."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    times = []
    for line in out.split():
        try:
            times.append(float(line.strip().strip(",")))
        except ValueError:
            pass
    return sorted(times)


def _measure_timing(path: str) -> tuple[Fraction, int, bool] | None:
    """(frame rate, frame count, variable?) from the real frame timestamps, or None if unmeasurable."""
    t = np.array(_frame_times(path))
    if len(t) < 3:
        return None
    d = np.diff(t)
    d = d[d > 1e-6]
    if not len(d):
        return None
    med = float(np.median(d))
    steady = np.abs(d - med) <= 0.2 * med
    # Average frame interval over the whole clip, counting a gap as the frames it skipped. Not the
    # median: millisecond timestamps (WebM) alternate 41 and 42 ms at 24 fps.
    slots = np.maximum(1, np.round(d / med))
    fps = float(slots.sum() / d.sum())
    irregular = 1.0 - float(np.mean(steady))
    span, expected = t[-1] - t[0], (len(t) - 1) * med
    gaps = abs(span - expected) > 0.01 * span
    vfr = irregular > 0.05 or gaps
    # an uneven clip has no exact rate of its own, so a nearby standard rate is the better output
    rate = _snap(fps, 0.05 if vfr else 0.015)
    count = int(round((span + med) * float(rate))) if vfr else len(t)
    return rate, count, vfr


def probe(path: str) -> ClipInfo:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError("no video stream in this file")
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    avg, nominal = _rate(v.get("avg_frame_rate")), _rate(v.get("r_frame_rate"))
    rate = avg or nominal or Fraction(24)
    nb = int(v.get("nb_frames") or 0)
    vfr = False
    # Browser and screen recordings (WebM from MediaRecorder, phone clips) often carry no usable
    # frame rate, or a header rate that hides uneven frame spacing, so the real timestamps are
    # always checked (container only, no decoding). Uneven clips are resampled onto an even grid
    # at their typical rate so picture and audio stay in sync.
    timing = _measure_timing(path)
    if timing:
        measured, count, vfr = timing
        nb = count
        if vfr or avg is None or abs(float(avg) - float(measured)) > 0.015 * float(measured):
            rate = measured
    if not nb:
        dur = float(v.get("duration") or data["format"].get("duration") or 0)
        nb = int(round(dur * float(rate)))
    pix = v.get("pix_fmt", "yuv420p")
    depth = 10 if ("10" in pix or "12" in pix) else 8
    br = int(v.get("bit_rate") or data["format"].get("bit_rate") or 0)

    def tag(k):
        val = v.get(k)
        return None if val in (None, "unknown", "reserved") else val

    # FFmpeg turns rotated video upright while decoding, so a 90/270 degree clip arrives with its
    # width and height swapped. Read it that way, or every frame is squashed into the wrong shape.
    width, height = int(v["width"]), int(v["height"])
    if _rotation(v) in (90, 270):
        width, height = height, width

    return ClipInfo(
        path=path, width=width & ~1, height=height & ~1,
        fps_num=rate.numerator, fps_den=rate.denominator, frame_count=nb,
        pix_fmt=pix, bit_depth=depth, codec=v.get("codec_name", "?"), bit_rate=br,
        has_audio=a is not None, audio_codec=a.get("codec_name") if a else None,
        color_primaries=tag("color_primaries"), color_transfer=tag("color_transfer"),
        color_space=tag("color_space"), color_range=tag("color_range"), vfr=vfr,
    )


def fps_filter(info: ClipInfo) -> str:
    """Filter prefix that puts a variable-rate clip's frames on an even grid (empty for normal clips)."""
    return f"fps={info.fps_num}/{info.fps_den}," if info.vfr else ""


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def iter_rgb_small(path: str, width: int, height: int, vf_prefix: str = ""):
    """Yield RGB24 frames downscaled to (width, height) for analysis."""
    args = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0",
            "-vf", f"{vf_prefix}scale={width}:{height}:flags=area,format=rgb24",
            *passthrough(), "-f", "rawvideo", "pipe:1"]
    n = width * height * 3
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            raw = _read_exact(proc.stdout, n)
            if raw is None:
                break
            yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


@dataclass
class YUVFrame:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def tobytes(self) -> bytes:
        return self.y.tobytes() + self.u.tobytes() + self.v.tobytes()


class YUVReader:
    """Sequential full-resolution planar YUV 4:2:0 reader (8- or 10-bit)."""

    def __init__(self, path: str, width: int, height: int, ten_bit: bool, vf_prefix: str = ""):
        self.w, self.h, self.ten = width, height, ten_bit
        self.dtype = np.uint16 if ten_bit else np.uint8
        self.pix = "yuv420p10le" if ten_bit else "yuv420p"
        self.cw, self.ch = (width + 1) // 2, (height + 1) // 2
        bpp = 2 if ten_bit else 1
        self.ysz = width * height * bpp
        self.csz = self.cw * self.ch * bpp
        args = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0",
                "-vf", f"{vf_prefix}scale={width}:{height}:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format={self.pix}",
                *passthrough(), "-f", "rawvideo", "-pix_fmt", self.pix, "pipe:1"]
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self) -> YUVFrame | None:
        raw = _read_exact(self.proc.stdout, self.ysz + 2 * self.csz)
        if raw is None:
            return None
        arr = np.frombuffer(raw, self.dtype)
        ny, nc = self.w * self.h, self.cw * self.ch
        return YUVFrame(
            arr[:ny].reshape(self.h, self.w),
            arr[ny:ny + nc].reshape(self.ch, self.cw),
            arr[ny + nc:].reshape(self.ch, self.cw),
        )

    def close(self):
        try:
            self.proc.stdout.close()
        finally:
            self.proc.kill()
            self.proc.wait()


class YUVWriter:
    def __init__(self, info: ClipInfo, out_path: str, ten_bit: bool, crf: int = 14,
                 preset: str = "medium", encoder: str = "libx264"):
        pix = "yuv420p10le" if ten_bit else "yuv420p"
        # The source's colour description is given twice. On the raw input it tags the frames we
        # pipe in (they are the source's own, unconverted pixels). Recent FFmpeg (e.g. 8.0) sets
        # the encoder's colour from the frames and treats -colorspace / -color_range on the output
        # as a conversion target, so untagged frames came out with unknown primaries and transfer,
        # re-matrixed as if they were BT.601. On the output it sets the encoder for older FFmpeg.
        color = []
        for flag, val in (("-color_primaries", info.color_primaries), ("-color_trc", info.color_transfer),
                          ("-colorspace", info.color_space), ("-color_range", info.color_range)):
            if val:
                color += [flag, val]
        audio = ["-an"]
        if info.has_audio:
            if (info.audio_codec or "").lower() in ("aac", "mp3", "ac3", "eac3", "alac", "opus"):
                audio = ["-map", "1:a:0?", "-c:a", "copy"]
            else:
                audio = ["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
        if encoder == "libx264":
            venc = ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", pix]
        elif encoder == "libx265":
            venc = ["-c:v", "libx265", "-crf", str(crf + 3), "-preset", preset, "-pix_fmt", pix, "-tag:v", "hvc1"]
        else:  # e.g. h264_nvenc / hevc_nvenc
            venc = ["-c:v", encoder, "-preset", "p6", "-rc", "vbr", "-cq", str(crf + 4), "-b:v", "0", "-pix_fmt", pix]
        args = [FFMPEG, "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{info.width}x{info.height}",
                "-r", f"{info.fps_num}/{info.fps_den}", *color, "-i", "pipe:0",
                "-i", info.path, "-map", "0:v:0", *audio, *venc, *color,
                "-movflags", "+faststart", out_path]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: YUVFrame):
        self.proc.stdin.write(frame.tobytes())

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode("utf8", "replace")
        code = self.proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg encode failed ({code}): {err.strip()}")

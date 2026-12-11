"""ffprobe / ffmpeg helpers: probing, raw frame decoding, and encoding."""

from __future__ import annotations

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

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den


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
    rate = Fraction(v.get("avg_frame_rate") or v.get("r_frame_rate") or "24/1")
    if rate == 0:
        rate = Fraction(v.get("r_frame_rate", "24/1"))
    nb = int(v.get("nb_frames") or 0)
    if not nb:
        dur = float(v.get("duration") or data["format"].get("duration") or 0)
        nb = int(round(dur * float(rate)))
    pix = v.get("pix_fmt", "yuv420p")
    depth = 10 if ("10" in pix or "12" in pix) else 8
    br = int(v.get("bit_rate") or data["format"].get("bit_rate") or 0)

    def tag(k):
        val = v.get(k)
        return None if val in (None, "unknown", "reserved") else val

    return ClipInfo(
        path=path, width=int(v["width"]) & ~1, height=int(v["height"]) & ~1,
        fps_num=rate.numerator, fps_den=rate.denominator, frame_count=nb,
        pix_fmt=pix, bit_depth=depth, codec=v.get("codec_name", "?"), bit_rate=br,
        has_audio=a is not None, audio_codec=a.get("codec_name") if a else None,
        color_primaries=tag("color_primaries"), color_transfer=tag("color_transfer"),
        color_space=tag("color_space"), color_range=tag("color_range"),
    )


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def iter_rgb_small(path: str, width: int, height: int):
    """Yield RGB24 frames downscaled to (width, height) for analysis."""
    args = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0",
            "-vf", f"scale={width}:{height}:flags=area,format=rgb24",
            "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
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

    def __init__(self, path: str, width: int, height: int, ten_bit: bool):
        self.w, self.h, self.ten = width, height, ten_bit
        self.dtype = np.uint16 if ten_bit else np.uint8
        self.pix = "yuv420p10le" if ten_bit else "yuv420p"
        self.cw, self.ch = (width + 1) // 2, (height + 1) // 2
        bpp = 2 if ten_bit else 1
        self.ysz = width * height * bpp
        self.csz = self.cw * self.ch * bpp
        args = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0",
                "-vf", f"scale={width}:{height}:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format={self.pix}",
                "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", self.pix, "pipe:1"]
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

"""Output settings shared by the CLI and the app. Plain data, so importing it needs no FFmpeg or OpenCV.

Quality is an x264 CRF; libx265 gets +3 and NVENC +4 in video.YUVWriter, so each name means roughly
the same picture quality in every format. Standard is visually indistinguishable from the source
(VMAF ~97 on a re-encode); High and Max leave more headroom for clips that will be edited and
exported again, at about 1.5x and 2x the file size.
"""

QUALITY = {"standard": 16, "high": 12, "max": 10}
FORMATS = {"h264": "libx264", "h265": "libx265"}
ENCODERS = ("libx264", "libx265", "h264_nvenc", "hevc_nvenc")
PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")

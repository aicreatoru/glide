"""Glide entry point.

    python -m glide                       # open the Glide app in your browser
    python -m glide clip.mp4              # smooth a file from the command line -> clip_glide.mp4
    python -m glide clip.mp4 -o out.mp4 --quality high --format h265
    python -m glide clip.mp4 --compare    # also write a before/after video with the AICreatorU logo
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .output import ENCODERS, FORMATS, PRESETS, QUALITY


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="glide", description="Smooth out choppy, stuttering AI video. "
                                 "With no file, opens the Glide app in your browser.")
    ap.add_argument("input", nargs="?", help="video to smooth (omit to open the app)")
    ap.add_argument("-o", "--output", help="output path (default: <input>_glide.mp4)")
    ap.add_argument("-q", "--quality", choices=list(QUALITY), default="standard",
                    help="standard (default): looks the same as the original; high / max: bigger files with more "
                         "headroom for clips you will edit and export again")
    ap.add_argument("-f", "--format", choices=list(FORMATS), default="h264",
                    help="h264 (default): plays everywhere; h265: about half the file size, needs a newer player")
    adv = ap.add_argument_group("advanced")
    adv.add_argument("--crf", type=int, metavar="N",
                     help="exact quality (0-51, lower = better and bigger); overrides --quality "
                          "(standard 16, high 12, max 10)")
    adv.add_argument("--encoder", choices=ENCODERS,
                     help="video encoder; overrides --format (h264_nvenc / hevc_nvenc use an NVIDIA GPU)")
    adv.add_argument("--preset", choices=PRESETS, default="medium",
                     help="x264/x265 speed: slower = smaller file at the same quality (default medium)")
    adv.add_argument("--period", type=int, choices=range(2, 9), metavar="2-8",
                     help="force the stutter cadence (frames per cycle) instead of detecting it; "
                          "Wan-family clips are usually 4")
    ap.add_argument("--compare", action="store_true",
                    help="also write a side-by-side before/after video (<output>_before_after.mp4)")
    ap.add_argument("--json", action="store_true", help="print the result summary as JSON")
    ap.add_argument("--port", type=int, default=0, help="app: port to listen on (default: a free port)")
    ap.add_argument("--no-browser", action="store_true", help="app: don't open a browser window")
    args = ap.parse_args(argv)

    if not args.input:
        from .server import serve
        return serve(port=args.port, open_browser=not args.no_browser)

    from .pipeline import available_encoders, smooth_file

    if not os.path.isfile(args.input):
        print(f"glide: no such file: {args.input}", file=sys.stderr)
        return 2
    if args.crf is not None and not 0 <= args.crf <= 51:
        print("glide: --crf must be between 0 and 51", file=sys.stderr)
        return 2
    crf = args.crf if args.crf is not None else QUALITY[args.quality]
    encoder = args.encoder or FORMATS[args.format]
    if encoder not in available_encoders():
        print(f"glide: your FFmpeg doesn't include the {encoder} encoder. "
              f"Install a full FFmpeg build or choose another --format / --encoder.", file=sys.stderr)
        return 2
    out = args.output or f"{os.path.splitext(args.input)[0]}_glide.mp4"

    def show(stage: str, frac: float, detail: str):
        if not args.json:
            print(f"\r  {round(frac * 100):3d}%  {detail:<60}", end="", flush=True)

    result = smooth_file(args.input, out, crf=crf, encoder=encoder, preset=args.preset, period=args.period,
                         on_progress=show)
    if args.compare and result["status"] == "smoothed":
        from .compare import make_comparison
        cmp_path = f"{os.path.splitext(out)[0]}_before_after.mp4"
        show("comparing", 1.0, "Making the before/after video")
        make_comparison(args.input, out, cmp_path)
        result["comparison"] = cmp_path
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    print()
    if result["status"] == "even":
        print("  Motion is already even. Nothing to fix, no file written.")
    else:
        print(f"  Wrote {out} ({result['bytes'] / 1e6:.1f} MB)")
        if result.get("comparison"):
            print(f"  Wrote {result['comparison']}")
        print(f"  {result['rebuilt']} of {result['frames']} frames rebuilt | stutters "
              f"{result['hitches_before']} -> {result['hitches_after']} | jitter -{result['jitter_reduction']}% | "
              f"{result['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

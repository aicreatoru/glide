"""Glide entry point.

    python -m glide                       # open the Glide app in your browser
    python -m glide clip.mp4              # smooth a file from the command line -> clip_glide.mp4
    python -m glide clip.mp4 -o out.mp4 --crf 14
    python -m glide clip.mp4 --compare    # also write a before/after video with the AICreatorU logo
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="glide", description="Smooth out choppy, stuttering AI video. "
                                 "With no file, opens the Glide app in your browser.")
    ap.add_argument("input", nargs="?", help="video to smooth (omit to open the app)")
    ap.add_argument("-o", "--output", help="output path (default: <input>_glide.mp4)")
    ap.add_argument("--crf", type=int, default=16, help="x264 quality, lower = higher quality (default 16)")
    ap.add_argument("--compare", action="store_true",
                    help="also write a side-by-side before/after video (<output>_before_after.mp4)")
    ap.add_argument("--json", action="store_true", help="print the result summary as JSON")
    ap.add_argument("--port", type=int, default=0, help="app: port to listen on (default: a free port)")
    ap.add_argument("--no-browser", action="store_true", help="app: don't open a browser window")
    args = ap.parse_args(argv)

    if not args.input:
        from .server import serve
        return serve(port=args.port, open_browser=not args.no_browser)

    from .pipeline import smooth_file

    if not os.path.isfile(args.input):
        print(f"glide: no such file: {args.input}", file=sys.stderr)
        return 2
    out = args.output or f"{os.path.splitext(args.input)[0]}_glide.mp4"

    def show(stage: str, frac: float, detail: str):
        if not args.json:
            print(f"\r  {round(frac * 100):3d}%  {detail:<60}", end="", flush=True)

    result = smooth_file(args.input, out, crf=args.crf, on_progress=show)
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
        print(f"  Wrote {out}")
        if result.get("comparison"):
            print(f"  Wrote {result['comparison']}")
        print(f"  {result['rebuilt']} of {result['frames']} frames rebuilt | stutters "
              f"{result['hitches_before']} -> {result['hitches_after']} | jitter -{result['jitter_reduction']}% | "
              f"{result['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

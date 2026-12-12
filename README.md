<p align="center">
  <img src="docs/media/glide-logo.svg" width="72" height="72" alt="Glide logo">
  &nbsp;&nbsp;&nbsp;
  <a href="https://aicreatoru.com"><img src="glide/web/aicreatoru-logo.png" height="56" alt="AICreatorU"></a>
</p>

<h1 align="center">Glide</h1>

<p align="center"><b>Make choppy AI video glide.</b><br>
A free tool from <a href="https://aicreatoru.com">AICreatorU</a> that removes the stutter from Happy Wan and other AI-generated clips.</p>

<p align="center">
  <a href="https://aicreatoru.github.io/glide/"><b>Website &amp; step-by-step guide</b></a> ·
  <a href="https://github.com/aicreatoru/glide/archive/refs/heads/main.zip"><b>Download</b></a> ·
  <a href="https://aicreatoru.com/tools/rayus-studio"><b>Use it free online</b></a> ·
  <a href="https://aicreatoru.github.io/glide/media/glide-before-after.mp4"><b>Watch the before/after video</b></a>
</p>

<p align="center">
  <a href="https://aicreatoru.github.io/glide/media/glide-before-after.mp4"><img src="docs/media/before-after.jpg" alt="A before/after video made by Glide, with the AICreatorU logo. Click to play." width="900"></a><br>
  <sub>Left: the original AI clip. Right: after Glide. Click to play the video.</sub>
</p>

> **No install?** Glide is also built into [Rayus Studio](https://aicreatoru.com/tools/rayus-studio) on aicreatoru.com.
> Create a free account at [aicreatoru.com](https://aicreatoru.com), then open Rayus Studio. It's free on videos you make there, and uploaded clips get free runs every day.

---

Many AI video generators, Happy Wan (HappyWan) especially, produce motion with an uneven rhythm: one
frame barely moves, the next jumps twice as far, and the pattern repeats every few frames (every 4th
frame on Happy Wan). On screen it reads as a small, constant stutter.

Glide fixes that without regenerating your video:

1. **Measures the motion.** It tracks movement frame by frame with optical flow and finds the repeating rhythm of the stutter in each shot.
2. **Rebuilds the off-beat frames.** It works out the moment each frame really shows, and replaces only the frames that land at the wrong moment with motion-compensated in-betweens.
3. **Keeps everything else.** Frame count, frame rate, colour, audio and every on-beat frame are untouched. Scene cuts and deliberate freeze frames are detected and left alone.

Typical result on a 7-second clip: about a quarter of the frames rebuilt, stutters cut by over 90%, done in under 30 seconds on a normal desktop CPU. Clips whose motion is already even are reported as such and left unchanged.

Everything runs on your own computer. Your videos are never uploaded anywhere.

## The app

Drop a video in and Glide shows the result on the same page: drag across the frame to wipe between
before and after, switch to side by side, and slow playback to ½× or ¼× to see the difference.
Download the smoothed video, or a ready-to-post **before/after video** (both versions side by side,
labelled, with the AICreatorU logo).

Two output settings sit under the drop zone, and Glide remembers your choice:

| Setting | Options |
|---|---|
| **Quality** | **Standard** (default) looks the same as the original. **High** and **Max** keep more detail for clips you'll edit and export again, at about 1.5× and 2× the file size. |
| **Format** | **H.264** (default) plays everywhere. **H.265** makes files about half the size and plays on phones, Macs, VLC and newer PCs. |

<p align="center"><img src="docs/media/app.png" alt="Glide's results page" width="680"></p>

## Quick start

You need **Python 3.10+** and **FFmpeg**.

| | Windows | macOS | Linux |
|---|---|---|---|
| Python | [python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH") | `brew install python` | usually installed |
| FFmpeg | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |

Then download Glide (green **Code** button → **Download ZIP**, or `git clone`) and start it:

- **Windows:** right-click the ZIP → **Extract All**, open `glide-main`, then the `glide-main` folder inside it, and double-click **`Glide.bat`**.
  Windows hides the `.bat` ending, so look for the file called **Glide** whose type is *Windows Batch File*.
  If you see "Windows protected your PC", click **More info → Run anyway**.
- **macOS:** double-click **`Glide.command`** (first time: right-click → Open)
- **Linux:** run `sh glide.sh`

The [website](https://aicreatoru.github.io/glide/#start) walks through every step, with copy-paste instructions for each system.

The first run installs the two Python packages Glide needs (NumPy and OpenCV). Glide then opens in your browser. Drop a video in, watch the before/after comparison and download the smoothed copy.

Keep the Glide window open while you use it; close it (or press Ctrl+C) to quit. Temporary files are deleted when it closes.

## Command line

```sh
pip install -r requirements.txt

python -m glide                       # open the app in your browser
python -m glide clip.mp4              # smooth a file -> clip_glide.mp4
python -m glide clip.mp4 -o out.mp4   # choose the output path
python -m glide clip.mp4 -q high      # quality: standard (default), high or max
python -m glide clip.mp4 -f h265      # format: h264 (default) or h265 (about half the file size)
python -m glide clip.mp4 --compare    # also write clip_glide_before_after.mp4
python -m glide clip.mp4 --json       # print the result as JSON
```

Advanced options:

| Option | Meaning |
|---|---|
| `--crf N` | exact quality, 0–51, lower = better and bigger (overrides `-q`; standard 16, high 12, max 10) |
| `--encoder NAME` | `libx264`, `libx265`, `h264_nvenc` or `hevc_nvenc` (NVIDIA GPU); overrides `-f` |
| `--preset NAME` | x264/x265 speed, `ultrafast` … `veryslow`; slower = smaller file at the same quality (default `medium`) |
| `--period N` | force the stutter cadence (2–8 frames per cycle) instead of detecting it |

GPU encoding only speeds up the final encode. Most of the time goes into measuring motion and
rebuilding frames, which run on the CPU either way.

App options: `--port 8000` to use a fixed port, `--no-browser` to not open a window.

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `GLIDE_FFMPEG`, `GLIDE_FFPROBE` | found on PATH | full path to the FFmpeg tools |
| `GLIDE_MAX_UPLOAD_MB` | 4096 | largest video the app accepts |
| `GLIDE_FONT` | a system bold font | font file for the before/after video's labels |

## How it works, in more detail

- **Portrait and rotated video.** 9:16 clips are analysed at the same scale as landscape ones, and phone videos with a rotation flag come out upright.
- **Frame timing.** Glide reads every frame's timestamp first. Clips whose frames aren't evenly spaced (browser and screen recordings, WebM files, some phone videos) are resampled to an even frame rate, so picture and audio stay in sync.
- **Shots.** Scene cuts are found from three signals (luma difference, colour-histogram distance, and how badly optical flow explains the next frame), so the cadence is measured per shot and nothing is blended across a cut. Held frames of three or more are treated as deliberate freezes.
- **Cadence.** Inside each shot, Glide measures how far each frame moves and finds the repeating pattern (period 2–8 frames). Shots with steady motion, intentional limited animation, or too little motion to measure are left as they are.
- **Retiming.** The cadence gives the true moment each frame shows. Frames close to an even grid are copied; the rest are synthesised from their two neighbours with bidirectional DIS optical flow and occlusion-aware blending.
- **Quality gates.** Before rendering, frames with motion too large or too ambiguous to interpolate are kept as they were. After rendering, each new frame is checked again, and any that don't sit cleanly between their neighbours are replaced by the nearest original.
- **Output.** H.264 (x264, CRF 16 by default) or H.265, with the original audio, frame rate and colour tags copied over. 10-bit sources stay 10-bit.

## Project layout

```
glide/
  __main__.py   app + command line entry point
  server.py     local web server (127.0.0.1 only)
  pipeline.py   analyse -> plan -> render, with progress
  output.py     quality and format presets shared by the app and command line
  video.py      ffprobe / ffmpeg decoding and encoding
  metrics.py    per-frame motion and colour measurements
  detect.py     cuts, freezes, cadence and the retiming plan
  interp.py     in-between frame synthesis
  render.py     streams the clip and writes the smoothed copy
  compare.py    the before/after video
  web/index.html  the app's page
docs/           the project website (GitHub Pages)
```

## License

MIT. See [LICENSE](LICENSE). Glide uses NumPy (BSD), OpenCV (Apache 2.0) and FFmpeg (installed separately).

---

<p align="center">Glide is made by <a href="https://aicreatoru.com"><b>AICreatorU</b></a>. Create AI video at <a href="https://aicreatoru.com">aicreatoru.com</a>.</p>

#!/usr/bin/env python3
"""Astral Age Sprint — grader entrypoint (standard library only).

The pilot video (video.mp4, 60s vertical) is made before entry by
generate_video.py in this repository. The judge sees 8 stills of it,
so this program hands in the sheet: it copies keyframes.jpg — built
from video.mp4 with the exact ffprobe/ffmpeg commands in the bounty
rules — to the make.fun output directory as entry.png and prints
that path.
"""

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    sheet = os.path.join(HERE, "keyframes.jpg")
    if not os.path.isfile(sheet):
        raise SystemExit(f"missing stills sheet: {sheet}")
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(sheet, out)
    size = os.path.getsize(out)
    if size > 1_048_576:
        raise SystemExit(f"entry.png over the 1 MiB gate: {size} bytes")
    print(out)


if __name__ == "__main__":
    main()

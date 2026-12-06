#!/usr/bin/env python3
"""Cut the AI-chat screenshots down to the pieces the 100-taka Short shows.

Source: the user's own ChatGPT screenshots (they are not stored in this repository).
Every crop stays inside the chat column, so the sidebar with the user's other chat
titles, the window buttons and the account labels never reach the video.

    .venv/bin/python motion_graphics_poc/crop_screen.py "/path/to/folder/with/screenshots"

Outputs (assets/screen/):
    chat_prompt.png   the typed prompt in the composer, with the send button
    chat_post1.png    the three lines of post 1
    chat_post2.png    the three lines of post 2
    chat_post3.png    the three lines of post 3

The three post crops are 414 x 120 px: only the text lines of each answer card, so
the "Writing" status row, the card tools and the floating "..." button are left out.
The boxes below are pixel coordinates in the 1365 x 767 screenshots; for screenshots
of another size, scale them by (width / 1365, height / 767).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "assets" / "screen"
REF_W, REF_H = 1365, 767

# (output name, screenshot file, (left, top, right, bottom) in the reference size)
CROPS = [
    ("chat_prompt.png", "Screenshot 2026-12-06 081728.png", (460, 265, 1240, 481)),
    ("chat_post1.png", "Screenshot 2026-12-06 081736.png", (478, 467, 892, 587)),   # stops above the "..." button
    ("chat_post2.png", "Screenshot 2026-12-06 081746.png", (478, 145, 892, 265)),
    ("chat_post3.png", "Screenshot 2026-12-06 081746.png", (478, 421, 892, 541)),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="folder that contains the screenshots")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [name for _, name, _ in CROPS if not (args.source / name).exists()]
    if missing:
        sys.exit(f"missing screenshot(s) in {args.source}: {', '.join(missing)}")
    for out_name, src_name, (l, t, r, b) in CROPS:
        im = Image.open(args.source / src_name).convert("RGB")
        sx, sy = im.width / REF_W, im.height / REF_H
        box = (round(l * sx), round(t * sy), round(r * sx), round(b * sy))
        crop = im.crop(box)
        crop.save(OUT / out_name, optimize=True)
        print(f"{out_name}: {src_name} {box} -> {crop.width}x{crop.height}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Cut the user's ChatGPT screenshot down to the prompt the 100-taka Short shows.

Source: the user's own ChatGPT screenshot (it is not stored in this repository).
The crop stays inside the chat column, so the sidebar with the user's other chat
titles, the window buttons and the account labels never reach the video.

    .venv/bin/python motion_graphics_poc/crop_screen.py "/path/to/folder/with/screenshots"

Output (assets/screen/):
    chat_prompt.png   the typed prompt in the composer, with the send button

One retouch is applied, on the user's request (2026-12-07): the red spell-check
underline under "Muktagacha" is painted over with the composer's background colour.
No text, number or other pixel of the screenshot is changed.

The box below is in pixel coordinates of the 1365 x 767 screenshot; for a screenshot
of another size, scale it by (width / 1365, height / 767).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "assets" / "screen"
REF_W, REF_H = 1365, 767

PROMPT = ("chat_prompt.png", "Screenshot 2026-12-06 081728.png", (460, 265, 1240, 481))
# The spell-check underline, in chat_prompt.png pixels: it lies under "Muktagacha" on the second line.
UNDERLINE_BOX = (502, 90, 600, 100)
RED_MIN = 8            # a pixel counts as part of the red mark when R - max(G, B) is above this


def remove_underline(im: Image.Image) -> tuple[Image.Image, int]:
    """Paint the red spell-check underline over with the background colour; return (image, pixels changed)."""
    a = np.asarray(im.convert("RGB")).copy()
    l, t, r, b = UNDERLINE_BOX
    region = a[t:b, l:r].astype(int)
    redness = region[..., 0] - np.maximum(region[..., 1], region[..., 2])
    mark = redness > RED_MIN
    if not mark.any():
        return im, 0
    plain = region[(redness <= 2) & (region.mean(axis=2) < 60)]       # the empty background around the mark
    bg = np.median(plain, axis=0).astype(np.uint8) if len(plain) else np.array((27, 27, 27), np.uint8)
    region[mark] = bg
    a[t:b, l:r] = region
    return Image.fromarray(a, "RGB"), int(mark.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="folder that contains the screenshot")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_name, src_name, (l, t, r, b) = PROMPT
    if not (args.source / src_name).exists():
        sys.exit(f"missing screenshot in {args.source}: {src_name}")
    im = Image.open(args.source / src_name).convert("RGB")
    sx, sy = im.width / REF_W, im.height / REF_H
    box = (round(l * sx), round(t * sy), round(r * sx), round(b * sy))
    crop = im.crop(box)
    crop, changed = remove_underline(crop)
    crop.save(OUT / out_name, optimize=True)
    print(f"{out_name}: {src_name} {box} -> {crop.width}x{crop.height}; spell-check underline: {changed} px removed")


if __name__ == "__main__":
    main()

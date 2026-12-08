#!/usr/bin/env python3
"""Cut the user's ChatGPT screenshot down to the prompt the 100-taka Short shows.

Source: the user's own ChatGPT screenshot (it is not stored in this repository).
The crop stays inside the chat column, so the sidebar with the user's other chat
titles, the window buttons and the account labels never reach the video.

    .venv/bin/python motion_graphics_poc/crop_screen.py "/path/to/folder/with/screenshots"

Output (assets/screen/):
    chat_prompt.png   the typed prompt in the composer, with the send button

Two retouches are applied to the crop; no word, number or other pixel is changed:
  1. the red spell-check underline under "Muktagacha" is painted over with the
     composer's background colour (the user's request, 2026-12-07);
  2. the square brackets around the product, the price and the shop on the second
     line are cut out and the line is closed up (the reviewer's request, 2026-12-08:
     on a phone they read as unfilled template placeholders). The words between them
     stay exactly as they were typed.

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
# The second line of the prompt ("পণ্য: [handbag], দাম: [100] টাকা, দোকান: [Rohan bag house], ...").
ROW_BAND = (66, 104)   # y range of that line in chat_prompt.png pixels
INK_MIN = 150          # a pixel counts as text when the mean of its RGB is above this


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


def remove_brackets(im: Image.Image) -> tuple[Image.Image, list[tuple[int, int]]]:
    """Cut the square brackets out of the second line and close the line up.

    The brackets are found by their shape, not by fixed columns: a stem that runs from the top of
    the line to below its baseline, with a short stroke at its top and bottom on the side of the
    opening. Returns (image, [(x0, x1), ...]) with the column ranges that were cut out.
    """
    a = np.asarray(im.convert("RGB")).copy()
    t, b = ROW_BAND
    band = a[t:b]
    grey = band.mean(axis=2)
    ink = grey > INK_MIN
    dark = band[grey < 45]
    bg = np.median(dark, axis=0).astype(np.uint8) if len(dark) else np.array((27, 27, 27), np.uint8)
    width = band.shape[1]

    def col(x):
        """(number of text pixels, top row, bottom row) of a column of the line."""
        if x < 0 or x >= width:
            return 0, None, None
        ys = np.where(ink[:, x])[0]
        return (len(ys), int(ys.min()) + t, int(ys.max()) + t) if len(ys) else (0, None, None)

    def stem(x):
        n, y0, y1 = col(x)
        return 13 <= n <= 15 and y0 <= 82 and y1 >= 93

    def arm(x):                                  # the short top and bottom strokes of a bracket
        n, y0, y1 = col(x)
        return 0 < n <= 3 and y0 <= 82 and y1 >= 93

    groups: list[list[int]] = []
    for x in range(width):
        if stem(x):
            if groups and x == groups[-1][1] + 1:
                groups[-1][1] = x
            else:
                groups.append([x, x])
    removed = []
    for s0, s1 in groups:
        right = 0                                 # how many short strokes follow the stem on its right
        while right < 3 and arm(s1 + right + 1):
            right += 1
        left = 0                                  # ... and on its left
        while left < 3 and arm(s0 - left - 1):
            left += 1
        if right and not left:                    # "[" : the stem is on the left, the strokes go right
            x1 = s1 + right
            if col(x1 + 1)[0] == 0:               # ... and its right side bearing goes with it
                x1 += 1
            removed.append((s0, x1))
        elif left and not right:                  # "]" : the stem is on the right, the strokes go left
            removed.append((s0 - left, s1))
        else:
            raise SystemExit(f"unexpected tall column at x={s0}-{s1} in the prompt line")
    for x0, x1 in sorted(removed, reverse=True):  # right to left, so that the columns on the left stay valid
        fill = np.tile(bg, (b - t, x1 - x0 + 1, 1))
        band[:, x0:] = np.concatenate([band[:, x1 + 1:], fill], axis=1)
    a[t:b] = band
    return Image.fromarray(a, "RGB"), removed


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
    crop, cut = remove_brackets(crop)
    crop.save(OUT / out_name, optimize=True)
    print(f"{out_name}: {src_name} {box} -> {crop.width}x{crop.height}; spell-check underline: {changed} px removed; "
          f"brackets cut out at x={cut}")


if __name__ == "__main__":
    main()

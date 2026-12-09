"""Bengali text and small text sprites for the 100-taka Short.

One family (Hind Siliguri) in two weights, so headings, posts, labels and captions read as one design:
its Bengali digit 1 (১) has a flag and a stem and cannot be mistaken for a Latin "S" (fourteenth
review; Anek Bangla's ১ is an S-curve, which made "১০০" read as "S00"). The glyphs are shaped with
HarfBuzz and rasterised through FreeType (render_short.FontFace), so conjuncts stay joined. The
older 13-second scripts (render_short.py, render_hook.py) keep their own font.

Everything here works on the *ink* of the text (the pixels that are actually drawn), not on the
font's line box: sizes, positions and centres are those of the drawn letters. In text that is not
already Bold, the Bengali digits are set in Bold (see digit_runs).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from render_short import FontFace

ROOT = Path(__file__).resolve().parent
SEMIBOLD = FontFace(ROOT / "assets" / "HindSiliguri-SemiBold.ttf")
BOLD = FontFace(ROOT / "assets" / "HindSiliguri-Bold.ttf")
FACES = {"semibold": SEMIBOLD, "bold": BOLD}

TOP_PAD, BOTTOM_PAD = 0.26, 0.16    # em of extra canvas above / below the line box: Hind Siliguri Bold
LINE_BASELINE = 0.94                 # draws its tallest signs up to 1.15 em above the baseline


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def baseline_in_mask(size):
    """Row of the text baseline inside a mask made by `shaped_mask` (first line of the text)."""
    return (TOP_PAD + LINE_BASELINE) * size


DIGITS = "০১২৩৪৫৬৭৮৯"


def digit_runs(text, weight="semibold"):
    """Split text into (run, weight) pairs: runs of Bengali digits are set in Bold, the rest in
    `weight`. SemiBold draws the digit 1 (১) as a leaf; Bold draws the flag and the stem, so every
    number in the video shows the same unmistakable ১ (fourteenth review)."""
    runs = []
    for ch in text:
        w = "bold" if ch in DIGITS else weight
        if runs and runs[-1][1] == w:
            runs[-1][0].append(ch)
        else:
            runs.append([[ch], w])
    return [("".join(chars), w) for chars, w in runs]


@lru_cache(maxsize=2048)
def _text(text: str, size: int, weight: str):
    if weight == "bold" or not any(ch in DIGITS for ch in text):
        mask = FACES[weight].mask(text, size, TOP_PAD, BOTTOM_PAD)
    else:
        mask = FACES[weight].mask_lines([[(run, FACES[w]) for run, w in digit_runs(line, weight)]
                                         for line in text.split("\n")], size, TOP_PAD, BOTTOM_PAD)
    return mask, ink_box(mask)


def shaped_mask(text: str, size: int, weight: str = "bold"):
    """A shaped grayscale mask; lines are separated by "\\n"."""
    return _text(text, size, weight)[0]


def ink_text(text, size, weight="bold"):
    """(mask, (left, top, right, bottom) of its ink)."""
    return _text(text, size, weight)


def measure(text, size, weight="bold"):
    """(width, height) of the drawn text."""
    left, top, right, bottom = _text(text, size, weight)[1]
    return right - left, bottom - top


def text_fit(text, max_width, size, weight="bold", minimum=20):
    while size > minimum and measure(text, size, weight)[0] > max_width:
        size -= 1
    return size


def ink_box(mask):
    """(left, top, right, bottom) of the drawn pixels of a text mask (the mask has side bearings and
    room for vowel signs that are not used)."""
    a = np.asarray(mask)
    rows = np.where(a.max(axis=1) > 0)[0]
    cols = np.where(a.max(axis=0) > 0)[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def ink_bounds(mask):
    """The left and right edge of the drawn pixels of a text mask."""
    left, _, right, _ = ink_box(mask)
    return left, right


def draw_text(img, text, center, y, size, color, max_width, weight="bold"):
    """Draw text with its ink centred on `center` and the top of its ink at y; returns (ink width, ink height)."""
    size = text_fit(text, max_width, size, weight)
    mask, (left, top, right, bottom) = _text(text, size, weight)
    img.paste(Image.new("RGBA", mask.size, color + (255,)),
              (int(center - (right - left) / 2) - left, int(y) - top), mask)
    return right - left, bottom - top


def draw_text_left(img, text, x, y, size, color, max_width, weight="bold"):
    """Like draw_text, but with the left edge of the ink at x; returns (ink width, ink height)."""
    size = text_fit(text, max_width, size, weight)
    mask, (left, top, right, bottom) = _text(text, size, weight)
    img.paste(Image.new("RGBA", mask.size, color + (255,)), (int(x) - left, int(y) - top), mask)
    return right - left, bottom - top


def text_sprite(text, size, color, weight="bold", shadow=True, alpha=1.0):
    """A small RGBA sprite (the drawn text, cropped to its ink, plus a soft dark glow) to composite
    at a position. Returns (sprite, pad): `pad` is the glow margin on every side."""
    mask, (_left, top, _right, bottom) = _text(text, size, weight)
    mask = mask.crop((0, top, mask.width, bottom))
    pad = max(8, size // 5)
    sprite = Image.new("RGBA", (mask.width + pad * 2, mask.height + pad * 2), (0, 0, 0, 0))
    if shadow:
        # The blur is taken on a zero-padded copy: blurring the cropped mask itself repeats its
        # edge rows (Pillow extends the edges), so the glow never faded out and showed as a dark
        # band with a hard edge above and below the text.
        padded = Image.new("L", sprite.size, 0)
        padded.paste(mask, (pad, pad))
        glow = padded.filter(ImageFilter.GaussianBlur(max(3, size // 10)))
        tint = Image.new("RGBA", sprite.size, (0, 0, 0, int(170 * alpha)))
        sprite.paste(tint, (2, int(size * 0.05)), glow)
    sprite.paste(Image.new("RGBA", mask.size, color + (int(255 * alpha),)), (pad, pad), mask)
    return sprite, pad


def sprite_baseline(text, size, pad, weight="bold"):
    """Row of the text baseline inside the sprite that `text_sprite` makes for this text."""
    top = _text(text, size, weight)[1][1]
    return pad + baseline_in_mask(size) - top


def pill_sprite(text, size, fg, bg, border=None, alpha=1.0, pad_x=None, pad_y=None, weight="bold"):
    mask, (left, top, right, bottom) = _text(text, size, weight)
    pad_x = int(size * 0.75) if pad_x is None else pad_x
    pad_y = int(size * 0.26) if pad_y is None else pad_y
    w, h = right - left + pad_x * 2, bottom - top + pad_y * 2
    sprite = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2,
                        fill=(bg[0], bg[1], bg[2], int(bg[3] * alpha)),
                        outline=(border + (int(255 * alpha),)) if border else None, width=2)
    sprite.paste(Image.new("RGBA", mask.size, fg + (int(255 * alpha),)), (pad_x - left, pad_y - top), mask)
    return sprite


def paste_centered(frame, sprite, center_x, y, alpha=1.0):
    if alpha <= 0:
        return
    if alpha < 1:
        sprite = sprite.copy()
        sprite.putalpha(sprite.getchannel("A").point(lambda v: int(v * alpha)))
    frame.alpha_composite(sprite, (int(center_x - sprite.width / 2), int(y)))

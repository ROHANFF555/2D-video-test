#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short (twenty-sixth pass, 2026-12-11).

Timeline (21.4 s, see timeline.py): hook 4.6 s | screen 3.3 s | boost 8.9 s | ask 4.6 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the 2D scenes only, no captions, no chat scene
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 4.6 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264 at 8 Mbps (YouTube's recommended upload bitrate for 1080p30),
no audio; the voice is mixed by mix_100taka_tts.py.

What the user asked for on 2026-12-11, and what is on screen now:

* The first voice line says the whole question, "ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? কী করবে?" (3.0 s),
  so the hook is 4.6 s. The headline is whole on the first frame and moves up while the voice says
  "ডিজিটাল মার্কেটিংয়ে"; the question and the three options follow; the twist "এখনই খরচ করতাম না"
  is on screen at 3.07 s. The twist appears in its place - it does not come up from below - and
  stays until the hook ends.
* The calculation is a half-height card (400 px, not 810 px) shown in two parts. Part 1: before
  the boost 4 orders leave ৳320, and the boost is assumed to bring 3 more orders. When the voice
  has done with it, part 1 is wiped and part 2 comes in: 7 orders leave ৳460, "৳১৪০ বেশি", and
  what this example does not count.
* No still holds. The card no longer waits after the voice has finished, and every word of the
  voice has something moving on screen while it is spoken: the headline swells on "১০০ টাকা",
  the twist lights up word by word, the three posts arrive on "পোস্ট করে" and are looked at in
  turn on "পরীক্ষা করতাম", the chart's numbers count up, its pill swells and its frame ripples
  on "বুস্ট" and once more on "করতাম", the three assumed orders pop in on "তিনটি" and hop on
  "অর্ডার", and a light sweeps over "৳১৪০ বেশি" before it swells on "বেশি". A frame-by-frame
  scan of the rendered MP4 finds no stretch of 0.3 s or more without change; the longest stretch
  with almost no change is two frames (twenty-fifth and twenty-sixth passes: the posts arrive
  closer together, the bridge between the two parts of the calculation comes 0.07 s earlier and
  the sweep over the banner starts 0.07 s earlier).
* The chart carries three numbers (4, 1, 0 orders) in 120 px type with the amber notice
  "নমুনা সংখ্যা"; the calculation carries "নমুনা সংখ্যা · আসল ফলাফল নয়".
* The last 0.55 s return to the first frame of the hook (same background, same place for
  "১০০ টাকা?"), so the Short loops without a jump.

The text is one family in two weights (type_bn.py): Hind Siliguri SemiBold for running text and
Bold for numbers, chips and headlines. The prompt and post 1 are the user's own AI-chat text
(assets/screen/chat_prompt.png is the screenshot), re-typeset so that it can be read on a
phone. Two things differ from the screenshots: the prompt bubble shows the request only (the
product and the price are in post 1), and the price is 200 taka, so that 100 is only the boost
budget.

The product photo in post 1 is assets/screen/product_real.jpg when that file exists (the shop's own
photo, used as it is). Otherwise the AI-generated example photo product_example.jpg is used, and it
is labelled on screen as an example and not the real product.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timeline import MUSIC_HIT, SCENES, VOICE_START  # noqa: E402
from render_short import BG, CYAN, LIME, MUTED, PANEL, WHITE, pop, smooth  # noqa: E402
from type_bn import (baseline_in_mask, draw_text, draw_text_left, ease_out, ink_box, ink_text, measure,  # noqa: E402
                     pill_sprite, shaped_mask, sprite_baseline, text_fit, text_sprite)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
SOFT = (214, 224, 234)                 # white at medium brightness, for text that is not the point
EDGE = (46, 77, 91)                    # hairlines and quiet outlines
AMBER = (255, 205, 70)                 # the "sample numbers" notices: a caution colour, used nowhere else
AMBER_BG = (58, 44, 12)
# The Shorts interface covers the right ~150 px of the frame (like, comment, share) and its top
# bar reaches down to ~290 px; the channel name and title start at ~1480 px. Everything that
# matters therefore stays inside this box, and the voice line sits under it.
X0, X1 = 70, 930
CX = (X0 + X1) / 2                     # 500: the centre of the content, left of the frame's centre
TOP_Y, BOTTOM_Y = 300, 1200
CAPTION_SIZE, CAPTION_CY = 46, 1290    # one line, under the scene, above the channel name


def _starts():
    t, out = 0.0, {}
    for name, dur in SCENES:
        out[name] = round(t, 3)
        t += dur
    return out


START = _starts()
# Which voice lines belong to which scene (the hook carries two lines).
_SCENE_LINES = {"hook": (0, 1), "screen": (2,), "boost": (3, 4), "ask": (5,)}
VOICE_T = {name: tuple(round(VOICE_START[i] - START[name], 3) for i in idx) for name, idx in _SCENE_LINES.items()}

_TOP = np.array((9, 20, 35), dtype=float)
_BOTTOM = np.array((5, 11, 22), dtype=float)
_RAMP = np.linspace(0, 1, H)[:, None, None]
_GRADIENT = np.repeat((_TOP * (1 - _RAMP) + _BOTTOM * _RAMP).astype(np.uint8), W, axis=1)


def _soft_light(rgb, cx, cy, rx, ry, alpha):
    """A soft coloured light on a transparent layer (a gentle lift behind a scene)."""
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - cx) / rx, (yy - cy) / ry)
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    layer[..., 0], layer[..., 1], layer[..., 2] = rgb
    layer[..., 3] = (np.clip(1 - r, 0, 1) ** 2 * alpha).astype(np.uint8)
    return Image.fromarray(layer, "RGBA")


_GLOW = _soft_light((58, 132, 120), CX, 800, 780.0, 900.0, 74)         # behind the closing question
_BOOST_LIGHT = _soft_light((36, 118, 150), CX, 720, 820.0, 800.0, 50)  # behind the chart and the calculation


def _dots_layer(offset, alpha=1.0):
    """The slowly drifting dot grid of the hook, on a transparent layer."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for y in range(180 + offset, H, 84):
        for x in range(40, W, 84):
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(19, 36, 54, int(255 * alpha)))
    return layer


def clamp01(x):
    return max(0.0, min(1.0, x))


def lerp(a, b, k):
    return a + (b - a) * k


def ease_io(x):
    """0 -> 1 slowly at both ends (cubic)."""
    x = clamp01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def bump(t, t0, dur=0.36, amp=0.09):
    """Scale factor 1 -> 1 + amp -> 1 between t0 and t0 + dur."""
    k = (t - t0) / dur
    return amp * math.sin(math.pi * k) if 0 < k < 1 else 0.0


def background(t, style="plain", dots_t=None):
    """The dark gradient. "dots" adds the slowly drifting dot grid (the hook, and the last half
    second of the end card), "glow" a soft light behind the closing question, "boost" a cool one
    behind the chart and the calculation."""
    img = Image.fromarray(_GRADIENT, "RGB").convert("RGBA")
    if style == "dots":
        img.alpha_composite(_dots_layer(int(((t if dots_t is None else dots_t) * 30) % 84)))
    elif style == "glow":
        img.alpha_composite(_GLOW)
    elif style == "boost":
        img.alpha_composite(_BOOST_LIGHT)
    return img


def scaled(sprite, s):
    if abs(s - 1) < 1e-3:
        return sprite
    return sprite.resize((max(1, round(sprite.width * s)), max(1, round(sprite.height * s))), Image.LANCZOS)


def rotated(sprite, deg):
    if abs(deg) < 0.05:
        return sprite
    return sprite.rotate(deg, resample=Image.BICUBIC, expand=True)


def faded(sprite, alpha):
    if alpha >= 0.999:
        return sprite
    out = sprite.convert("RGBA") if sprite.mode != "RGBA" else sprite.copy()
    out.putalpha(out.getchannel("A").point(lambda v: int(v * alpha)))
    return out


def put(img, sprite, cx, cy, alpha=1.0):
    """Composite a sprite with its centre at (cx, cy)."""
    if alpha <= 0.004:
        return
    s = faded(sprite, alpha)
    img.alpha_composite(s, (round(cx - s.width / 2), round(cy - s.height / 2)))


def comp(layer, sprite, dx, dy):
    """Alpha-composite a sprite onto a layer at (dx, dy); parts outside the layer are clipped."""
    dx, dy = round(dx), round(dy)
    if sprite.mode != "RGBA":
        sprite = sprite.convert("RGBA")
    sx0, sy0 = max(0, -dx), max(0, -dy)
    sx1, sy1 = min(sprite.width, layer.width - dx), min(sprite.height, layer.height - dy)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if (sx0, sy0, sx1, sy1) != (0, 0, sprite.width, sprite.height):
        sprite = sprite.crop((sx0, sy0, sx1, sy1))
    layer.alpha_composite(sprite, (dx + sx0, dy + sy0))


def new_layer():
    """A transparent full-frame layer. Translucent shapes must be drawn here and then
    alpha-composited; ImageDraw on an RGBA frame replaces pixels instead of blending."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return layer, ImageDraw.Draw(layer)


def rounded_image(im, radius):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=radius, fill=255)
    im.putalpha(m)
    return im


def wrap_text(text, size, weight, max_width):
    """Greedy word wrap at spaces (the words are not changed)."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}".strip()
        if cur and measure(trial, size, weight)[0] > max_width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def bn(n):
    """A number in Bengali digits."""
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def mark_cx(ink_right, sprite, pad, mask, gap):
    """Centre x for a "?" sprite so that its ink starts `gap` px after the ink of the word before it."""
    left, _top, _right, _bottom = ink_box(mask)
    return ink_right + gap - left - pad + sprite.width / 2


def line_sprite(parts, size, weight="bold", shadow=True):
    """One line made of (text, colour) parts on a shared baseline. Returns (sprite, pad, spans),
    where spans holds the (x0, x1) of the ink of each part inside the sprite."""
    runs = [ink_text(text, size, weight) for text, _ in parts]
    xs, x = [], 0
    for mask, _ in runs:                      # the masks follow one another, as the words of a line do
        xs.append(x)
        x += mask.width
    left = min(x0 + box[0] for x0, (_, box) in zip(xs, runs))
    top = min(box[1] for _, box in runs)
    right = max(x0 + box[2] for x0, (_, box) in zip(xs, runs))
    bottom = max(box[3] for _, box in runs)
    pad = max(8, size // 5)
    w, h = right - left + pad * 2, bottom - top + pad * 2
    ink = Image.new("L", (w, h), 0)
    for x0, (mask, (_l, t, _r, _b)) in zip(xs, runs):
        tmp = Image.new("L", (w, h), 0)
        tmp.paste(mask, (pad + x0 - left, pad + t - top))
        ink = ImageChops.lighter(ink, tmp)
    sprite = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if shadow:
        glow = ink.filter(ImageFilter.GaussianBlur(max(3, size // 10)))
        sprite.paste(Image.new("RGBA", (w, h), (0, 0, 0, 170)), (2, int(size * 0.05)), glow)
    for x0, (mask, (_l, t, _r, _b)), (_, color) in zip(xs, runs, parts):
        sprite.paste(Image.new("RGBA", mask.size, color + (255,)), (pad + x0 - left, pad + t - top), mask)
    return sprite, pad, [(pad + x0 - left + l, pad + x0 - left + r) for x0, (_, (l, _, r, _)) in zip(xs, runs)]


def make_chip(text, size, fg, bg, border=None, pad_x=30, h=None, w=None, weight="bold"):
    """A pill with its text. With `h` (and `w`) the pills of a row have the same size whatever
    the height of their letters; otherwise the pill hugs the text."""
    mask, (left, top, right, bottom) = ink_text(text, size, weight)
    tw, th = right - left, bottom - top
    w = w or tw + pad_x * 2
    h = h or th + int(size * 0.5)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    if border:
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=bg, outline=border + (255,), width=4)
    else:
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=bg)
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), ((w - tw) // 2 - left, (h - th) // 2 - top), mask)
    return s


def _plain(text, size, color, weight="semibold"):
    """(sprite, pad) of text without the dark glow, for text that sits on a panel."""
    return text_sprite(text, size, color, weight, shadow=False)


# ----------------------------------------------------------------------------- the 100-taka card
NOTE_BASE = 74                         # the number on the card at scale 1 (the card is 300 x 150)


@lru_cache(maxsize=256)
def note_frame(scale):
    """A drawn 100-taka note without its number (an illustration, not a picture of a real note)."""
    w, h = int(300 * scale), int(150 * scale)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((2, 2, w - 3, h - 3), radius=int(22 * scale), fill=(22, 44, 58, 255),
                        outline=LIME + (255,), width=max(3, int(6 * scale)))
    inset = int(16 * scale)                       # a thin inner frame, like the border of a note
    frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(frame).rounded_rectangle((inset, inset, w - 1 - inset, h - 1 - inset), radius=int(11 * scale),
                                            outline=LIME + (64,), width=max(1, int(2 * scale)))
    s.alpha_composite(frame)
    return s


@lru_cache(maxsize=256)
def note_number(size):
    """The "১০০" of the card, cropped to what is drawn."""
    mask, (left, top, right, bottom) = ink_text("১০০", size, "bold")
    s = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    s.paste(Image.new("RGBA", mask.size, LIME + (255,)), (-left, -top), mask)
    return s


@lru_cache(maxsize=64)
def note_sprite(size, number_size=None):
    """The whole card: its frame and its number. `number_size` draws the number larger than the
    card's own scale would give it (no text of the video is set below 40 px)."""
    s = note_frame(size / NOTE_BASE).copy()
    num = note_number(number_size or size)
    s.alpha_composite(num, ((s.width - num.width) // 2, (s.height - num.height) // 2))
    return s


# ----------------------------------------------------------------------------- hook (0-4.6 s)
MARK_GAP = 16            # space between the ink of a word and its "?" (the review asked for a tight "টাকা?")
L1_Y, BIG_Y, Q_Y, CHIPS_Y = 365, 545, 770, 915
BIG_SIZE, MARK_SIZE = 196, 186                 # "১০০ টাকা?" is 842 px wide: inside x = 70..930
HOOK_L1, _ = text_sprite("ডিজিটাল মার্কেটিংয়ে", 104, CYAN, "semibold")
HOOK_BIG, _BIG_PAD = text_sprite("১০০ টাকা", BIG_SIZE, LIME, "bold")      # Bold: its "১" has the flag and the stem
HOOK_MARK, _HOOK_MARK_PAD = text_sprite("?", MARK_SIZE, LIME, "bold")
_big_mask = shaped_mask("১০০ টাকা", BIG_SIZE, "bold")
_b0, _btop, _b1, _bbot = ink_box(_big_mask)
BIG_TOTAL = (_b1 - _b0) + MARK_GAP + measure("?", MARK_SIZE, "bold")[0]      # centred by what is drawn
BIG_X0 = CX - BIG_TOTAL / 2                                  # left edge of the ink of "১০০ টাকা"
BIG_CX = BIG_X0 - _b0 + HOOK_BIG.width / 2
BIG_MARK_CX = mark_cx(BIG_X0 + (_b1 - _b0), HOOK_MARK, _HOOK_MARK_PAD, shaped_mask("?", MARK_SIZE, "bold"), MARK_GAP)
BIG_BASELINE = sprite_baseline("১০০ টাকা", BIG_SIZE, _BIG_PAD, "bold")               # row of the baseline inside HOOK_BIG
_MARK_BASELINE = sprite_baseline("?", MARK_SIZE, _HOOK_MARK_PAD, "bold")
BIG_MARK_CY = BIG_Y - HOOK_BIG.height / 2 + BIG_BASELINE - (_MARK_BASELINE - HOOK_MARK.height / 2)

Q_SIZE, Q_GAP = 132, 32
Q_WORDS = ("কী", "করবে")
_q_masks = [shaped_mask(w, Q_SIZE, "semibold") for w in Q_WORDS]
_q_sprites = [text_sprite(w, Q_SIZE, WHITE, "semibold")[0] for w in Q_WORDS]
_Q_WORD_BASELINE = sprite_baseline(Q_WORDS[0], Q_SIZE, text_sprite(Q_WORDS[0], Q_SIZE, WHITE, "semibold")[1], "semibold")
_q_b = [ink_box(m) for m in _q_masks]
_q_h = _q_masks[0].height
Q_MARK_SIZE = 200
Q_MARK, _Q_MARK_PAD = text_sprite("?", Q_MARK_SIZE, LIME, "semibold")
_qm_mask = shaped_mask("?", Q_MARK_SIZE, "semibold")
_qm0, _, _qm1, _ = ink_box(_qm_mask)
Q_INK_W = (sum(b - a for a, _, b, _ in _q_b)
           + sum((_q_masks[i].width - _q_b[i][2]) + Q_GAP + _q_b[i + 1][0] for i in range(len(Q_WORDS) - 1))
           + MARK_GAP + (_qm1 - _qm0))
Q_X0 = CX - Q_INK_W / 2                              # left edge of the ink of "কী"
Q_MASK_X0 = Q_X0 - _q_b[0][0]                        # left edge of the first word's mask
Q_WORD_CX = [Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:i]) + _q_masks[i].width / 2 for i in range(len(Q_WORDS))]
_q_last_left = Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:-1])
Q_MARK_CX = mark_cx(_q_last_left + _q_b[-1][2], Q_MARK, _Q_MARK_PAD, _qm_mask, MARK_GAP)
_Q_MARK_BASELINE = sprite_baseline("?", Q_MARK_SIZE, _Q_MARK_PAD, "semibold")
Q_MARK_CY = Q_Y - _q_sprites[0].height / 2 + _Q_WORD_BASELINE - (_Q_MARK_BASELINE - Q_MARK.height / 2)   # same baseline as the words

# The three ways to spend the money, numbered: they come back on the end card. Lime for the one
# the video is about, cyan for the others.
OPTIONS = (("১", "বুস্ট"), ("২", "পোস্ট"), ("৩", "অ্যাড"))
# (text colour, fill, outline) of the three options: lime for the one the video is about, cyan for
# the others, the third as an outline only.
OPTION_STYLES = ((BG, LIME + (255,), None), (BG, CYAN + (255,), None), (CYAN, (12, 26, 40, 255), CYAN))
HOOK_CHIPS = [make_chip(f"{n} {label}", 68, fg, bg, border, pad_x=30, h=104)
              for (n, label), (fg, bg, border) in zip(OPTIONS, OPTION_STYLES)]
_chip_gap = 22
_chip_x = CX - (sum(c.width for c in HOOK_CHIPS) + _chip_gap * 2) / 2
HOOK_CHIP_X = [_chip_x + sum(c.width + _chip_gap for c in HOOK_CHIPS[:i]) + HOOK_CHIPS[i].width / 2 for i in range(3)]

# The twist, as the voice says it: "এখনই" is the word that matters, so it is lime and underlined.
TWIST_SIZE = 92
TWIST_Y = 1085
TWIST, _TWIST_PAD, _TWIST_SPANS = line_sprite((("এখনই ", LIME), ("খরচ ", WHITE), ("করতাম ", WHITE), ("না", WHITE)), TWIST_SIZE, "bold")

# The voice: line 1 (3.00 s) says "ডিজিটাল মার্কেটিংয়ে" 0.01-1.31, "১০০ টাকা?" 1.48-2.26 and
# "কী করবে?" 2.44-2.97 s; line 2 (1.39 s) says "এখনই" 0.02-0.42, "খরচ" 0.47-0.70, "করতাম" 0.74-1.19
# and "না" 1.20-1.35.
HEAD_RISE, HEAD_RISE_T, HEAD_RISE_DUR = 420, 0.45, 1.00   # the headline starts in the middle of the frame and moves up
BIG_BUMP_T = 1.48                  # ... and swells as the voice says "১০০ টাকা?" (1.51-2.26 s)
Q_T = (2.28, 2.37, 2.46)             # কী, করবে, ? (the voice reaches them at 2.47 s)
CHIP_T = (2.54, 2.64, 2.74)          # the three options, one after the other
TWIST_T = VOICE_T["hook"][1] - 0.06  # 3.07: the twist is on screen just before the voice says it
TWIST_UL_T = VOICE_T["hook"][1] + 0.02      # "এখনই" is underlined as it is spoken
TWIST_WORD_T = tuple(VOICE_T["hook"][1] + d for d in (0.02, 0.47, 0.74, 1.18))   # each word lights up and swells as it is spoken


def put_big(img, s, y, wobble=0.0):
    """"১০০ টাকা?" as one unit, scaled about its centre: the gap before the "?" stays as tight as at full size."""
    put(img, scaled(HOOK_BIG, s), CX + (BIG_CX - CX) * s, y)
    put(img, scaled(rotated(HOOK_MARK, wobble), s), CX + (BIG_MARK_CX - CX) * s, y + (BIG_MARK_CY - BIG_Y) * s)


def put_line_words(img, sprite, spans, pad, cx, cy, scales, alphas, alpha=1.0):
    """A line drawn word by word, so that each word can swell and light up on its own.
    `spans` holds the (x0, x1) of the ink of each word inside the sprite (line_sprite)."""
    left = cx - sprite.width / 2
    for (x0, x1), s, a in zip(spans, scales, alphas):
        box = (max(0, int(x0 - pad)), 0, min(sprite.width, int(x1 + pad)), sprite.height)
        word = sprite.crop(box)
        if a < 0.999:
            word = faded(word, a)
        if abs(s - 1) > 1e-3:
            word = scaled(word, s)
        m, c = (x0 + x1) / 2, (box[0] + box[2]) / 2           # the word's centre, and the centre of its piece
        put(img, word, left + c + (m - c) * s, cy, alpha)


def shine(sprite, k, width=44, strength=95):
    """A soft band of light that sweeps across a pill from left to right (k: 0 -> 1)."""
    if not 0 < k < 1:
        return sprite
    w, h = sprite.size
    yy, xx = np.mgrid[0:h, 0:w]
    c = -width + (w + 2 * width) * k + (yy - h / 2) * 0.45
    band = np.clip(1 - np.abs(xx - c) / width, 0, 1)
    light = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    light.putalpha(ImageChops.multiply(Image.fromarray((band * strength).astype(np.uint8), "L"), sprite.getchannel("A")))
    return Image.alpha_composite(sprite, light)


def scene_hook(t):
    """“ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? কী করবে?” - the headline is whole on the first frame; the question
    and the three options follow; the twist “এখনই খরচ করতাম না” is on screen at 3.07 s."""
    img = background(t, "dots")
    # The first line starts at 80 % opacity, not lower: the first frame is also the cover of the
    # Short, and it used to be dim there (review of the twentieth pass). The end card returns to
    # exactly this frame, so the Short loops without a jump.
    rise = HEAD_RISE * (1 - ease_io((t - HEAD_RISE_T) / HEAD_RISE_DUR))   # ... in the middle of the frame, then it makes room
    put(img, HOOK_L1, CX, L1_Y + rise, 0.80 + 0.20 * clamp01(t / 0.08))
    put_big(img, 1 + bump(t, BIG_BUMP_T, dur=0.62, amp=0.05), BIG_Y + rise, 2 * math.sin(math.tau * t / 1.3))

    for i, sprite in enumerate(_q_sprites):              # the question, word by word
        a = clamp01((t - Q_T[i]) / 0.12)
        if a > 0:
            put(img, scaled(sprite, 0.7 + 0.3 * pop(clamp01((t - Q_T[i]) / 0.26))), Q_WORD_CX[i], Q_Y, a)
    a = clamp01((t - Q_T[2]) / 0.12)
    if a > 0:
        put(img, scaled(rotated(Q_MARK, 3 * math.sin(math.tau * t / 1.1 + 1.0)), 0.7 + 0.3 * pop(clamp01((t - Q_T[2]) / 0.26))),
            Q_MARK_CX, Q_MARK_CY, a)

    for i, chip in enumerate(HOOK_CHIPS):               # the three options, one after the other
        k = pop(clamp01((t - CHIP_T[i]) / 0.26))
        if k > 0:
            put(img, scaled(chip, k), HOOK_CHIP_X[i], CHIPS_Y + 5 * math.sin(math.tau * t / 1.4 - i * 0.9))

    a = smooth((t - TWIST_T) / 0.16)                     # the twist, in its place: it does not come up from below
    if a > 0:
        base = 0.94 + 0.06 * pop(clamp01((t - TWIST_T) / 0.26))
        scales = [base * (1 + 0.07 * math.sin(math.pi * clamp01((t - tw) / 0.30)) * (t > tw)) for tw in TWIST_WORD_T]
        put_line_words(img, TWIST, _TWIST_SPANS, _TWIST_PAD, CX, TWIST_Y, scales,
                       [0.5 + 0.5 * smooth((t - tw) / 0.14) for tw in TWIST_WORD_T], a)
        u = smooth((t - TWIST_UL_T) / 0.30)
        if u > 0:                                        # the line under "এখনই", as it is spoken
            d = ImageDraw.Draw(img)
            m = -TWIST.width / 2 + sum(_TWIST_SPANS[0]) / 2                 # the word's centre, from the line's centre
            x0, x1 = (m + (-TWIST.width / 2 + x - m) * scales[0] for x in _TWIST_SPANS[0])
            y = TWIST_Y + (TWIST.height / 2 - _TWIST_PAD + 14) * scales[0]
            d.line((CX + x0, y, CX + x0 + (x1 - x0) * u, y), fill=LIME + (255,), width=8)
    return img


# ----------------------------------------------------------------------------- screen (4.6-7.9 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PRODUCT_REAL = SCREEN_DIR / "product_real.jpg"            # the shop's own product photo, when it is added
PRODUCT_EXAMPLE = SCREEN_DIR / "product_example.jpg"      # AI-generated example photo (labelled on screen)
PANEL_X, PANEL_W, PANEL_TOP = X0, X1 - X0, TOP_Y          # 70, 860, 300
INNER_X, INNER_W = 24, PANEL_W - 48                       # the posts and the prompt, inside the chat panel
CHAT_BG = (22, 32, 46)                # a quiet navy panel
POST_BG = (24, 24, 27)
# The prompt as the user typed it (assets/screen/chat_prompt.png), without the facts in square
# brackets: they are in post 1 below. Two lines, broken after "জন্য".
BUBBLE_KEY_LINES = ("আমার দোকানের জন্য", "তিনটি ফেসবুক পোস্ট লিখে দাও।")
BUBBLE_SIZE = 48
BUBBLE_PAD, BUBBLE_PITCH = 14, 66
BUBBLE_H = round(BUBBLE_PAD + baseline_in_mask(BUBBLE_SIZE) + BUBBLE_PITCH + 0.16 * BUBBLE_SIZE + BUBBLE_PAD)
BUBBLE_Y = 16
COMP_EXTRA = 104                                         # room for the send button under the typed prompt
COMP_H = BUBBLE_H + COMP_EXTRA
TYPE_LINES = [(BUBBLE_KEY_LINES[0], BUBBLE_SIZE, WHITE, "bold", 0.02, 0.26),
              (BUBBLE_KEY_LINES[1], BUBBLE_SIZE, WHITE, "bold", 0.26, 0.54)]
SEND_T, MORPH_DUR = 0.62, 0.30                           # the prompt is sent after half a second of typing
SEND_BTN_X, SEND_BTN_BOTTOM = INNER_W - 70, 60           # the send button: from the card's left edge, and above its bottom edge
# The voice (line 3, 3.12 s), in seconds into the clip, read from the bursts of the sound (the
# file was measured, not listened to): "আগে" 0.02-0.28, "AI" 0.30-0.46, "দিয়ে" 0.48-0.70,
# "ফ্রি" 0.68-0.84, "পোস্ট" 0.86-1.28, "করে" 1.48-1.66, "পরীক্ষা" 1.76-2.22, "করতাম" 2.32-3.08.
POST_T = (1.00, 1.33, 1.66)                              # the three posts arrive as the voice says "পোস্ট করে"
BOUNCE_T = tuple(VOICE_T["screen"][0] + d for d in (1.47, 1.72, 1.97))   # ... each gives a small bounce as it says "ফ্রি পোস্ট করে"
BOUNCE_DUR = 0.30
TEST_T = tuple(VOICE_T["screen"][0] + d for d in (2.27, 2.55, 2.83))   # ... and is looked at in turn as it says "পরীক্ষা করতাম"
TEST_DUR = 0.28
POST_GAP = 8
PHOTO_W, PHOTO_IMG_H = 480, 337                          # the product photo of post 1 (the third review: a larger main post)
PHOTO_LABEL = "উদাহরণ ছবি"                              # the pill on the photo, when the photo is the example
BADGE = 56                                               # the post's number: a lime disc with the Bengali digit
# Posts 2 and 3: one compact tile each, side by side. The second review asked for less to read in
# this scene ("keep one post"), so the tiles carry the photo, the number and the post's name only.
TILE_H, TILE_PAD, TILE_GAP = 140, 12, 12
TILE_SIZE = 48                                           # "পোস্ট ২" in the tile
# Post 1 is the AI's own answer to that prompt, as it is in the user's screenshots (Screenshot
# 2026-12-06 081736.png): the headline, then the price. Its price line is set in two lines here,
# so that the price itself is the largest text of the post. The price is 200 taka (the review of
# 2026-12-10: 100 must be the boost budget only). The shop's address, which the AI also wrote, is
# not shown (the third review: less small text).
POST1_HEAD = "সুন্দর Handbag খুঁজছেন?"
POST1_PRICE = (("আপনার পছন্দের Handbag", WHITE, 48), ("মাত্র ২০০ টাকা!", LIME, 64))
HEAD_SIZE = 52


def badge_sprite(n):
    """The post's number: a lime disc with the Bengali digit at 40 px."""
    s = Image.new("RGBA", (BADGE, BADGE), (0, 0, 0, 0))
    ImageDraw.Draw(s).ellipse((0, 0, BADGE - 1, BADGE - 1), fill=LIME + (255,))
    draw_text(s, bn(n), BADGE / 2, (BADGE - measure(bn(n), 40, "bold")[1]) / 2, 40, BG, BADGE - 8, "bold")
    return s


def make_send_button():
    """The send button of the composer (drawn in the video's own colours)."""
    n = 88
    s = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.ellipse((0, 0, n - 1, n - 1), fill=LIME + (255,))
    d.line((n / 2, n * 0.72, n / 2, n * 0.28), fill=BG + (255,), width=7)
    d.line((n * 0.30, n * 0.46, n / 2, n * 0.28, n * 0.70, n * 0.46), fill=BG + (255,), width=7, joint="curve")
    return s


def draw_run(img, text, x, base, size, color, weight="semibold"):
    """Text with the left edge of its ink at x and its baseline on row `base`, so that the pieces of
    one line stay on one line whatever their ink height. Returns the x after the text."""
    mask, (left, _top, right, _bottom) = ink_text(text, size, weight)
    img.paste(Image.new("RGBA", mask.size, color + (255,)),
              (round(x) - left, round(base - baseline_in_mask(size))), mask)
    return x + (right - left)


def make_bubble():
    """The prompt as it stays on screen: the request in two lines."""
    s = Image.new("RGBA", (INNER_W, BUBBLE_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, INNER_W - 1, BUBBLE_H - 1), radius=24, fill=(18, 18, 18, 255))   # a plain card, no outline
    base = BUBBLE_PAD + baseline_in_mask(BUBBLE_SIZE)
    for line in BUBBLE_KEY_LINES:
        draw_run(s, line, 28, base, BUBBLE_SIZE, WHITE, "bold")
        base += BUBBLE_PITCH
    return s


def make_post1(product, real):
    """Post 1 in detail: a large product photo on the left with the AI's headline beside it and
    the price under them, in two lines."""
    pad = 18
    x0 = pad + PHOTO_W + 24
    col = INNER_W - x0 - pad
    head_lines = wrap_text(POST1_HEAD, HEAD_SIZE, "bold", col)
    y_text = pad + BADGE + 12
    for line in head_lines:
        y_text += measure(line, HEAD_SIZE, "bold")[1] + 14
    body_h = max(PHOTO_IMG_H, y_text - 14 - pad)
    price_y = pad + body_h + 14
    price_h = sum(measure(text, size, "bold")[1] for text, _, size in POST1_PRICE) + 10 * (len(POST1_PRICE) - 1)
    h = price_y + price_h + pad
    s = Image.new("RGBA", (INNER_W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, INNER_W - 1, h - 1), radius=24, fill=POST_BG + (255,))
    s.alpha_composite(post_photo(product, real), (pad, pad))
    if not real:                                            # the photo is an example: said on the photo itself
        s.alpha_composite(PHOTO_LABEL_SPRITE, (pad + 10, pad + PHOTO_IMG_H - PHOTO_LABEL_SPRITE.height - 10))
    s.alpha_composite(badge_sprite(1), (x0, pad))
    y = pad + BADGE + 12
    for line in head_lines:
        y += draw_text_left(s, line, x0, y, HEAD_SIZE, WHITE, col, "bold")[1] + 14
    y = price_y
    for text, color, size in POST1_PRICE:
        y += draw_text_left(s, text, pad, y, size, color, INNER_W - 2 * pad, "bold")[1] + 10
    return s


def make_photo_label():
    """The pill on post 1's photo: the photo is an example, not the real product (44 px)."""
    return pill_sprite(PHOTO_LABEL, 44, SOFT, (8, 12, 18, 225), None, pad_x=18, pad_y=9, weight="semibold")


def make_info_icon(size=44, color=SOFT):
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(s).ellipse((1, 1, size - 2, size - 2), outline=color + (255,), width=3)
    ImageDraw.Draw(s).ellipse((size / 2 - 3, size * 0.24, size / 2 + 3, size * 0.30), fill=color + (255,))
    ImageDraw.Draw(s).line((size / 2, size * 0.42, size / 2, size * 0.72), fill=color + (255,), width=5)
    return s


def load_screen():
    """The product photo for post 1."""
    return load_product()


def load_product():
    """The product photo of the posts: the shop's own photo when it is there, else the example photo."""
    if PRODUCT_REAL.exists():
        return Image.open(PRODUCT_REAL).convert("RGB"), True
    if PRODUCT_EXAMPLE.exists():
        return Image.open(PRODUCT_EXAMPLE).convert("RGB"), False
    return None, False


def product_image(product, real, size):
    """The product photo at `size`: the shop's own photo fitted to the frame, or the example photo
    cropped to the bag."""
    if product is None:
        s = Image.new("RGBA", size, (58, 58, 62, 255))
        draw_text(s, "পণ্যের ছবি এখানে বসবে", size[0] / 2, size[1] / 2 - 20, 30, SOFT, size[0] - 20, "semibold")
        return s
    if real:                                        # the shop's own photo: fill the frame, keep its proportions
        return ImageOps.fit(product, size, Image.LANCZOS).convert("RGBA")
    w, h = product.size                             # the example photo: the bag, cropped to the frame
    box = (round(0.2442 * w), round(0.2806 * h), round(0.7587 * w), round(0.9277 * h))   # 709 x 497 of 1376 x 768
    return product.crop(box).resize(size, Image.LANCZOS).convert("RGBA")


def post_photo(product, real):
    """The photo of post 1, cropped to its frame."""
    return rounded_image(product_image(product, real, (PHOTO_W, PHOTO_IMG_H)), 16)


def make_tile(n, product, real):
    """Post 2 or 3 as a compact tile: its photo, its number and its name."""
    w = (INNER_W - TILE_GAP) // 2
    s = Image.new("RGBA", (w, TILE_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, w - 1, TILE_H - 1), radius=24, fill=POST_BG + (255,))
    th = TILE_H - 2 * TILE_PAD
    tw = th                                               # a square thumbnail: the name beside it keeps its full size
    s.alpha_composite(rounded_image(product_image(product, real, (tw, th)), 12), (TILE_PAD, TILE_PAD))
    x = TILE_PAD + tw + 16
    s.alpha_composite(badge_sprite(n), (x, (TILE_H - BADGE) // 2))
    label = f"পোস্ট {bn(n)}"
    draw_text_left(s, label, x + BADGE + 14, (TILE_H - measure(label, TILE_SIZE, "bold")[1]) // 2, TILE_SIZE, WHITE,
                   w - (x + BADGE + 14) - TILE_PAD, "bold")
    return s


SEND_BTN = make_send_button()
BUBBLE = make_bubble()
PHOTO_LABEL_SPRITE = make_photo_label()
_POST_SPRITES = {}


def screen_metrics(post1):
    """(y of post 1, y of the two tiles, height of the chat panel).
    The panel starts as the composer alone and grows downwards as the answer arrives."""
    y_post = BUBBLE_Y + BUBBLE_H + 12
    y_prev = y_post + post1.height + POST_GAP
    return y_post, y_prev, y_prev + TILE_H + BUBBLE_Y


def draw_typed(layer, t):
    """The prompt as it is typed, in the bubble's own layout (so nothing jumps when it is sent)."""
    d = ImageDraw.Draw(layer)
    base = BUBBLE_PAD + baseline_in_mask(BUBBLE_SIZE)
    for i, (text, size, color, weight, t0, t1) in enumerate(TYPE_LINES):
        n = int(round(len(text) * clamp01((t - t0) / (t1 - t0))))
        x = 28
        if n:
            x = draw_run(layer, text[:n], x, base, size, color, weight)
        typing = t0 <= t < t1                                  # the caret: solid while typing, blinking while it waits
        waiting = t < t0 and (i == 0 or t >= TYPE_LINES[i - 1][5])
        if (typing or waiting) and (typing or int(t * 8) % 2 == 0):
            d.rectangle((x + 5, base - size * 0.78, x + 9, base + size * 0.14), fill=LIME + (255,))
        base += BUBBLE_PITCH


def scene_screen(t, shots):
    """“আগে AI দিয়ে ফ্রি পোস্ট করে পরীক্ষা করতাম।” - the prompt is typed in half a second and sent; the
    panel grows as post 1 arrives in detail and posts 2 and 3 as two compact tiles."""
    product, real = shots
    img = background(t, "plain")
    km = ease_io((t - SEND_T) / MORPH_DUR)                 # the composer card becomes the prompt bubble
    grow = [ease_out((t - tp) / 0.34) for tp in POST_T]
    if id(shots) not in _POST_SPRITES:
        _POST_SPRITES[id(shots)] = (make_post1(product, real), make_tile(2, product, real), make_tile(3, product, real))
    post1, post2, post3 = _POST_SPRITES[id(shots)]
    y_post, y_prev, full_h = screen_metrics(post1)
    panel_h = round(lerp(COMP_H + 2 * BUBBLE_Y, full_h, smooth((t - SEND_T - 0.10) / 0.55)))

    panel = Image.new("RGBA", (PANEL_W, panel_h), CHAT_BG + (255,))
    if km >= 1:                                             # the prompt, once it has been sent
        panel.alpha_composite(BUBBLE, (INNER_X, BUBBLE_Y))
    if grow[0] > 0:                                         # post 1 in detail ...
        k = 1 + bump(t, BOUNCE_T[0], dur=BOUNCE_DUR, amp=0.045)
        put(panel, scaled(post1, k), INNER_X + post1.width / 2, y_post + post1.height / 2 + 36 * (1 - grow[0]), grow[0])
    for i, p, px in ((1, post2, INNER_X), (2, post3, INNER_X + post2.width + TILE_GAP)):   # ... then posts 2 and 3, side by side
        if grow[i] > 0:
            k = 1 + bump(t, BOUNCE_T[i], dur=BOUNCE_DUR, amp=0.045)
            put(panel, scaled(p, k), px + p.width / 2, y_prev + p.height / 2 + 14 * (1 - grow[i]), grow[i])
    for i, (px, py, pw, ph) in enumerate(((INNER_X, y_post, post1.width, post1.height),
                                          (INNER_X, y_prev, post2.width, TILE_H),
                                          (INNER_X + post2.width + TILE_GAP, y_prev, post3.width, TILE_H))):
        k = math.sin(math.pi * clamp01((t - TEST_T[i]) / TEST_DUR)) if t > TEST_T[i] else 0.0
        if k > 0.01:                                       # each post is looked at in turn: a lime outline that comes and goes
            ol = Image.new("RGBA", (pw + 12, ph + 12), (0, 0, 0, 0))
            ImageDraw.Draw(ol).rounded_rectangle((1, 1, pw + 10, ph + 10), radius=28, outline=LIME + (int(255 * k),), width=5)
            panel.alpha_composite(ol, (px - 6, py - 6))
    mask = Image.new("L", (PANEL_W, panel_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, PANEL_W - 1, panel_h - 1), radius=34, fill=255)
    panel.putalpha(ImageChops.multiply(panel.getchannel("A"), mask))
    img.alpha_composite(panel, (PANEL_X, PANEL_TOP))       # no outline: the panel and the posts are plain cards

    if km < 1:
        rh = round(COMP_H + (BUBBLE_H - COMP_H) * km)
        card = Image.new("RGBA", (INNER_W, rh), (0, 0, 0, 0))
        ImageDraw.Draw(card).rounded_rectangle((0, 0, INNER_W - 1, rh - 1), radius=24, fill=(18, 18, 18, 255))
        if km > 0:                                         # the lime outline of the composer fades as it is sent
            ol = Image.new("RGBA", (INNER_W, rh), (0, 0, 0, 0))
            ImageDraw.Draw(ol).rounded_rectangle((1, 1, INNER_W - 2, rh - 2), radius=23,
                                                 outline=LIME + (int(255 * (1 - km)),), width=2)
            card.alpha_composite(ol)
        if t < SEND_T:
            draw_typed(card, t)
        else:
            card.alpha_composite(BUBBLE, (0, 0))
        btn_x, btn_y = SEND_BTN_X, rh - SEND_BTN_BOTTOM
        comp(card, faded(SEND_BTN, 1 - smooth(km / 0.45)), btn_x - SEND_BTN.width // 2, btn_y - SEND_BTN.height // 2)
        put(img, card, PANEL_X + INNER_X + INNER_W / 2, PANEL_TOP + BUBBLE_Y + rh / 2)
        tr = (t - SEND_T) / 0.4                            # the tap on the send button
        if 0 < tr < 1:
            fx, fd = new_layer()
            bx = PANEL_X + INNER_X + SEND_BTN_X
            by = PANEL_TOP + BUBBLE_Y + COMP_H - SEND_BTN_BOTTOM
            r = 46 + 24 * tr
            fd.ellipse((bx - r, by - r, bx + r, by + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
            img.alpha_composite(fx)
    return img


_SCREEN_LAST = {}


def screen_last_frame(shots):
    """The last frame of the screen scene; the boost scene dissolves out of it."""
    if id(shots) not in _SCREEN_LAST:
        _SCREEN_LAST[id(shots)] = scene_screen(dict(SCENES)["screen"] - 1 / FPS, shots)
    return _SCREEN_LAST[id(shots)]


# ----------------------------------------------------------------------------- boost (7.9-16.8 s)
DISSOLVE_T = 0.24                      # the posts of the last scene dissolve into this chart
# Sample numbers, not a real result. The table keeps both counts for the record, messages and
# confirmed orders, but the chart shows the orders only (the third review asked for fewer, larger
# numbers): 4, 1 and 0.
RESP = ((12, 4), (8, 1), (3, 0))
ORDERS = tuple(orders for _, orders in RESP)             # (4, 1, 0)
FRAME_ALPHA = 0.42                     # the frame round the picked post: a quiet outline
DIMMED = 0.42                          # how much of the other two posts is left once post 1 is picked
TITLE_Y = 340
PLOT_L, PLOT_R = X0 + 30, X1 - 30
BASE_Y = 1090                          # the bars stand on this line
BAR_MAX_H = 440                        # the tallest bar (4 orders)
GROUP_CX = (230, 500, 770)
BAR_W = 150
NUM_GAP = 12                           # between the top of a bar and the number above it
NUM_SIZE = 120                         # the three numbers of the chart
PILL_Y = 486                           # the pills above post 1: "সবচেয়ে বেশি", then "১০০ টাকা বুস্ট"
GROW_T = (0.15, 0.45, 0.75)            # step 1: the posts go out one by one, their bars grow from the baseline ...
GROW_DUR = (0.70, 0.55, 0.30)          # ... and the numbers above them count up
# The voice, in seconds into each clip, read from the bursts of the sound (the files were
# measured, not listened to). Line 4 (0.15 s into the scene, 3.64 s) says "শুধু" 0.04-0.30,
# "বেশি" 0.32-0.58, "অর্ডার" 0.60-0.76, "আসা" 0.78-1.00, "পোস্টেই" 1.02-1.40, "১০০" 1.48-1.68,
# "টাকা" 1.74-1.94, "দিয়ে" 2.06-2.70, "বুস্ট" 2.72-3.30, "করতাম" 3.44-3.62. Line 5 (3.94 s,
# 4.78 s) says "ধরা যাক" 0.03-0.58, "বুস্টে" 0.84-1.40, "আরও" 1.54-1.82, "তিনটি" 1.98-2.34,
# "অর্ডার" 2.36-2.62, "এলে" 2.64-2.96, "১৪০" 3.16-3.96, "টাকা" 4.00-4.20, "বেশি" 4.24-4.44,
# "থাকে" 4.48-4.74.
SEL_T = VOICE_T["boost"][0] + 0.77     # step 2: post 1 is picked as the voice says "আসা পোস্টেই"
SEL_FADE = 0.45
CHECK_T, CHECK_DUR = SEL_T + 0.25, 0.45   # ... its check mark pops a moment later
MOST_T = SEL_T + 0.08                  # ... and it is named the one with the most orders
NOTE_T = VOICE_T["boost"][0] + 1.59    # the 100 taka goes to post 1 as the voice says "১০০"
SHINE_T, SHINE_DUR = NOTE_T + 0.32, 0.70   # ... a light sweeps over the pill while it says "টাকা দিয়ে" ...
BOOST_T = VOICE_T["boost"][0] + 2.66    # ... the pill swells and the frame ripples as it says "বুস্ট"
RIPPLE_DUR = 0.86
DONE_T, DONE_DUR = VOICE_T["boost"][0] + 3.40, 0.34   # ... and both move once more as it says "করতাম"
CALC_T = VOICE_T["boost"][1] - 0.10    # step 3: the chart leaves, the calculation takes its place
BEFORE_T = CALC_T + 0.12               # ... part 1, the column "বুস্টের আগে", as the voice says "ধরা যাক"
BRIDGE_T = CALC_T + 0.86               # ... what the boost is assumed to bring, as it says "বুস্টে"
BRIDGE2_T = CALC_T + 1.56              # ... "আরও ৩টি অর্ডার", as it says "আরও"
BAGS_T = tuple(CALC_T + d for d in (2.00, 2.12, 2.24))        # ... the three orders pop in as it says "তিনটি"
BAGS_HOP_T = tuple(CALC_T + d for d in (2.46, 2.56, 2.66))    # ... and hop as it says "অর্ডার"
BAGS_HOP_DUR = 0.24
WIPE_T = CALC_T + 2.86                 # ... part 1 is wiped as the voice says "এলে" ...
WIPE_DUR = 0.26
PART2_T = CALC_T + 3.04                # ... and part 2 comes in for "১৪০"
AFTER_T = PART2_T                      # ... the column "বুস্টের পরে"
BANNER_T = CALC_T + 3.25               # ... ৳140 more, as it says "১৪০"
FOOT_T = CALC_T + 3.62                 # ... what this example does not count
BANNER_SHINE_T, BANNER_SHINE_DUR = CALC_T + 3.89, 0.42   # ... a light sweeps over the banner as it says "টাকা" ...
BANNER_PULSE_T = CALC_T + 4.34         # ... and the banner swells as it says "বেশি"
# The sample calculation for post 1. A bag sells at 200 taka and costs the shop 120; the 100 taka
# is the boost. Before the boost the post has 4 orders: 4 x 200 - 4 x 120 = 320. If the boost brings
# 3 more orders (an assumption, not a result), 7 orders leave 7 x 200 - 7 x 120 - 100 = 460, which
# is 140 more. What is left is not called profit: packaging and delivery are not part of this
# example, and their real amounts are not known.
PRICE, COST, AD, EXTRA = 200, 120, 100, 3
_ORDERS = RESP[0][1]
_BEFORE = _ORDERS * (PRICE - COST)
_AFTER_ORDERS = _ORDERS + EXTRA
_AFTER = _AFTER_ORDERS * (PRICE - COST) - AD
assert (_BEFORE, _AFTER, _AFTER - _BEFORE) == (320, 460, 140)
# The card is half as tall as in the last pass (400 px, not 810 px) and is shown in two parts:
# the numbers stand in the left column, what the boost does in the right one.
CALC_X, CALC_Y, CALC_W, CALC_H = X0, 560, X1 - X0, 400      # the card: y 560..960
CALC_TITLE_Y, CALC_TOP_Y = 440, 520                          # the title and the price line, above the card
COL_L, COL_R = 280, 705
ROW_Y = {"notice": 619, "head": 702, "orders": 764, "sum": 849, "line": 920}   # the rows of the card, by their centre
ROW_MID = (ROW_Y["head"] + ROW_Y["line"]) / 2                # the right column is centred on the middle of the rows
FOOT_Y = CALC_Y + CALC_H + 45                                # the note under the card
BRIDGE_BOX = None                             # the assumption, in the right column: set where its content is known
_NUM_INK_H = max(measure(bn(v), NUM_SIZE, "bold")[1] for v in ORDERS)


def make_bag_icon(size=50, color=LIME):
    """A shopping bag, drawn: one of the orders the boost is assumed to bring."""
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    half = size * 0.39
    top = size * 0.34
    d.arc((size / 2 - size * 0.2, size * 0.06, size / 2 + size * 0.2, top + size * 0.28), 180, 360,
          fill=color + (255,), width=max(3, round(size * 0.09)))
    d.rounded_rectangle((size / 2 - half, top, size / 2 + half, size - 3), radius=size * 0.12, fill=color + (255,))
    return s


def make_notice(text, size):
    """A caution pill: an info icon and the text in amber on a dark amber ground. Used only for
    the notices that the numbers are sample numbers."""
    mask, (left, top, right, bottom) = ink_text(text, size, "semibold")
    icon = make_info_icon(size, AMBER)
    pad_x, pad_y = int(size * 0.55), int(size * 0.26)
    tw, th = right - left, bottom - top
    w, h = pad_x * 2 + icon.width + 12 + tw, max(icon.height, th) + pad_y * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=AMBER_BG + (255,), outline=AMBER + (255,), width=2)
    s.alpha_composite(icon, (pad_x, (h - icon.height) // 2))
    s.paste(Image.new("RGBA", mask.size, AMBER + (255,)), (pad_x + icon.width + 12 - left, (h - th) // 2 - top), mask)
    return s


def make_check_ring(r=26):
    """A ring with a tick: the mark of the picked post (a ring, not a bright disc)."""
    n = 2 * r + 8
    s = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    c = n / 2
    d.ellipse((c - r, c - r, c + r, c + r), fill=BG + (255,), outline=LIME + (255,), width=3)
    d.line([(c - 12, c + 1), (c - 4, c + 10), (c + 13, c - 9)], fill=LIME + (255,), width=6, joint="curve")
    return s


def make_selected_label():
    """“✓ পোস্ট ১”: the post that is picked - the check mark is lime, the name stays white."""
    mask, (left, top, right, bottom) = ink_text("পোস্ট ১", 46, "bold")
    ring = make_check_ring()
    w, h = ring.width + 12 + right - left, max(ring.height, bottom - top)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    s.alpha_composite(ring, (0, (h - ring.height) // 2))
    s.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (ring.width + 12 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


SELECTED_LABEL = make_selected_label()
CHECK_RING = make_check_ring()
CHART_TITLE, _CHART_TITLE_PAD = _plain("কোন পোস্টে কত অর্ডার?", 44, SOFT)
SAMPLE_TAG = make_notice("নমুনা সংখ্যা", 44)
GROUP_LABELS = [text_sprite(f"পোস্ট {bn(i + 1)}", 48, WHITE, "bold", shadow=False)[0] for i in range(3)]
MOST_PILL = make_chip("সবচেয়ে বেশি", 44, BG, LIME + (255,), None, pad_x=26, h=80)
BOOST_PILL = make_chip(f"{bn(AD)} টাকা বুস্ট", 48, BG, LIME + (255,), None, pad_x=28, h=88)
# The calculation: the notice, the price line, one column of numbers for each part, the banner and the note.
CALC_TITLE, _CALC_TITLE_PAD, _ = line_sprite((("বুস্টের হিসাব", CYAN),), 48, "bold", shadow=False)
SAMPLE_STRIP = make_notice("নমুনা সংখ্যা · আসল ফলাফল নয়", 46)
CALC_TOP, _ = _plain(f"ব্যাগের দাম {bn(PRICE)} টাকা · খরচ {bn(COST)} টাকা", 46, SOFT)
BEFORE_SPRITES = (_plain("বুস্টের আগে", 48, CYAN, "bold"), _plain(f"{bn(_ORDERS)}টি অর্ডার", 56, WHITE, "bold"),
                  _plain(f"৳{bn(_BEFORE)}", 104, WHITE, "bold"), _plain(f"{bn(_ORDERS * PRICE)} − {bn(_ORDERS * COST)}", 46, SOFT))
AFTER_SPRITES = (_plain("বুস্টের পরে", 48, LIME, "bold"), _plain(f"{bn(_AFTER_ORDERS)}টি অর্ডার", 56, WHITE, "bold"),
                 _plain(f"৳{bn(_AFTER)}", 104, LIME, "bold"),
                 _plain(f"{bn(_AFTER_ORDERS * PRICE)} − {bn(_AFTER_ORDERS * COST)} − {bn(AD)}", 46, SOFT))
COLUMN_STAGGER = ((0.0, 0.13, 0.28, 0.48), (0.0, 0.10, 0.16, 0.34))   # header, orders, what is left, the sum behind it: part 1, part 2
COLUMN_ROWS = ("orders", "sum", "line")
BRIDGE_NOTE = note_sprite(30, 40)              # the card stays small; its "১০০" is set at 40 px like the rest
BRIDGE_T1, _ = _plain("টাকা বুস্টে", 46, WHITE, "bold")     # the note in front of it is the "১০০" of this line
BRIDGE_L2, _ = _plain(f"আরও {bn(EXTRA)}টি অর্ডার", 46, WHITE, "bold")
BRIDGE_PAD, BRIDGE_NOTE_GAP = 26, 12


def _ink(sprite):
    """(left, right, offset) of what is drawn inside a sprite: the offset is the ink's centre
    from the sprite's centre."""
    left, _top, right, _bottom = sprite.getchannel("A").getbbox()
    return left, right, (left + right) / 2 - sprite.width / 2


_t1_l, _t1_r, _t1_off = _ink(BRIDGE_T1)
_l2_l, _l2_r, _l2_off = _ink(BRIDGE_L2)
_bridge_ink_w = max(BRIDGE_NOTE.width + BRIDGE_NOTE_GAP + (_t1_r - _t1_l), _l2_r - _l2_l)
BRIDGE_BOX = (COL_R - _bridge_ink_w / 2 - BRIDGE_PAD, ROW_Y["head"] - 8, COL_R + _bridge_ink_w / 2 + BRIDGE_PAD, ROW_Y["line"] + 8)
_bridge_x0 = BRIDGE_BOX[0] + BRIDGE_PAD                    # the left edge of what is drawn
BRIDGE_NOTE_X = _bridge_x0 + BRIDGE_NOTE.width / 2
BRIDGE_T1_X = _bridge_x0 + BRIDGE_NOTE.width + BRIDGE_NOTE_GAP + (_t1_r - _t1_l) / 2 - _t1_off     # the sprites' centres
BRIDGE_L2_X = _bridge_x0 + (_l2_r - _l2_l) / 2 - _l2_off
BRIDGE_NOTE_Y = BRIDGE_T1_Y = ROW_MID - 58
BRIDGE_L2_Y = ROW_MID - 2
BAG_ICON = make_bag_icon(50)                 # the three orders the boost is assumed to bring
BAGS_Y, BAG_GAP = ROW_MID + 64, 78
BANNER = make_chip(f"৳{bn(_AFTER - _BEFORE)} বেশি", 72, BG, LIME + (255,), None, pad_x=36, h=100)
FOOT_TEXT, _FOOT_PAD = _plain("প্যাকেজিং ও ডেলিভারির খরচ বাদ", 46, SOFT)
FOOT_ICON = make_info_icon(46)
_foot_w = FOOT_ICON.width + 12 + (FOOT_TEXT.width - 2 * _FOOT_PAD)
FOOT_ICON_X = CX - _foot_w / 2 + FOOT_ICON.width / 2
FOOT_TEXT_CX = CX + _foot_w / 2 - (FOOT_TEXT.width - 2 * _FOOT_PAD) / 2


def chart_layer(t):
    """The three posts and their confirmed orders (sample numbers): one bar each, the number
    above it in large type and the post's name under it."""
    layer, d = new_layer()
    sel = smooth((t - SEL_T) / SEL_FADE)                 # step 2: post 1 is picked
    d.line((PLOT_L, BASE_Y, PLOT_R, BASE_Y), fill=(70, 96, 118, 255), width=3)          # the axis
    for i in range(3):
        x = clamp01((t - GROW_T[i]) / GROW_DUR[i])
        grow = smooth(x)
        if grow <= 0:
            continue
        cx = GROUP_CX[i]
        val = ORDERS[i]
        dim = 1.0 if i == 0 else 1 - (1 - DIMMED) * sel  # the other two step back once post 1 is picked
        h = BAR_MAX_H * val / max(ORDERS) * grow
        if h >= 2:
            d.rounded_rectangle((cx - BAR_W / 2, BASE_Y - h, cx + BAR_W / 2 - 1, BASE_Y - 1),
                                radius=min(14, h / 2), fill=LIME + (int(255 * dim),))
        num, pad = text_sprite(bn(round(val * x)), NUM_SIZE, LIME if val else SOFT, "bold", shadow=False)   # counts up as the bar grows
        put(layer, num, cx, BASE_Y - h - NUM_GAP - (num.height / 2 - pad), clamp01(grow * 1.6) * dim)   # the same gap under every number
        ly = BASE_Y + 20 + GROUP_LABELS[i].height / 2
        if i == 0:                                         # "পোস্ট ১" makes room for the check mark, which pops in beside it
            shift = (CHECK_RING.width / 2 + 6) * sel
            put(layer, GROUP_LABELS[0], cx + shift, ly)
            k = min(pop((t - CHECK_T) / CHECK_DUR), 1.1) if sel > 0 else 0.0
            if k > 0.05:
                put(layer, scaled(CHECK_RING, k), cx + shift - GROUP_LABELS[0].width / 2 - 4 - CHECK_RING.width / 2, ly)
        else:                                              # the other two stay as they are
            put(layer, GROUP_LABELS[i], cx, ly, dim)
    if sel > 0:                                            # a quiet lime frame round the picked post
        x0, x1 = GROUP_CX[0] - 125, GROUP_CX[0] + 125
        y0 = BASE_Y - BAR_MAX_H - NUM_GAP - _NUM_INK_H - 16
        y1 = BASE_Y + 20 + GROUP_LABELS[0].height + 18
        tr = clamp01((t - BOOST_T) / RIPPLE_DUR) if t > BOOST_T else 0.0
        lit = math.sin(math.pi * tr)                        # ... that lights up as the voice says "বুস্ট" ...
        if t > DONE_T:                                      # ... and again as it says "করতাম"
            lit = max(lit, math.sin(math.pi * clamp01((t - DONE_T) / DONE_DUR)))
        d.rounded_rectangle((x0, y0, x1, y1), radius=30, outline=LIME + (int(255 * (FRAME_ALPHA + (1 - FRAME_ALPHA) * lit) * sel),),
                            width=2 + round(3 * lit))
        if 0 < tr < 1:                                      # ... and sends out a ripple
            e = 8 + 34 * ease_out(tr)
            d.rounded_rectangle((x0 - e, y0 - e, x1 + e, y1 + e), radius=30 + e, outline=LIME + (int(235 * (1 - tr)),), width=5)
    ma = smooth((t - MOST_T) / 0.25) * (1 - smooth((t - NOTE_T + 0.10) / 0.14))   # "সবচেয়ে বেশি" leaves before the next pill arrives ...
    if ma > 0:
        put(layer, scaled(MOST_PILL, 0.8 + 0.2 * pop(clamp01((t - MOST_T) / 0.28))), GROUP_CX[0],
            PILL_Y + 12 * (1 - smooth((t - MOST_T) / 0.25)), ma)
    na = smooth((t - NOTE_T) / 0.3)                        # ... gives way to the 100 taka as the voice says "১০০" ...
    if na > 0:
        s = 0.8 + 0.2 * pop(clamp01((t - NOTE_T) / 0.3))
        if t > BOOST_T:                                    # ... and swells as the voice says "বুস্ট" ...
            s *= 1 + 0.08 * math.sin(math.pi * clamp01((t - BOOST_T) / 0.45))
        s *= 1 + bump(t, DONE_T, dur=DONE_DUR, amp=0.07)   # ... and once more as it says "করতাম"
        put(layer, scaled(shine(BOOST_PILL, (t - SHINE_T) / SHINE_DUR), s), GROUP_CX[0], PILL_Y + 14 * (1 - na), na)
    return layer


def calc_layer(t):
    """The calculation, in a half-height card with two parts. Part 1: before the boost 4 orders
    leave ৳320, and the boost is assumed to bring 3 more orders. Part 2: after it 7 orders leave
    ৳460, which is ৳140 more, and what this example does not count. Part 1 is wiped when the voice
    has done with it."""
    layer, d = new_layer()
    d.rounded_rectangle((CALC_X, CALC_Y, CALC_X + CALC_W - 1, CALC_Y + CALC_H - 1), radius=34,
                        fill=PANEL + (255,), outline=EDGE + (255,), width=2)
    put(layer, CALC_TOP, CX, CALC_TOP_Y)                  # the price line, above the card
    put(layer, SAMPLE_STRIP, CX, ROW_Y["notice"])         # the notice stays through both parts
    p1 = 1 - smooth((t - WIPE_T) / WIPE_DUR)              # part 1 is wiped ...
    if p1 > 0:
        dx = -70 * (1 - p1)
        a = smooth((t - BEFORE_T) / 0.26)
        put(layer, BEFORE_SPRITES[0][0], COL_L + dx, ROW_Y["head"] + 14 * (1 - a), a * p1)
        for k in (1, 2, 3):
            a = smooth((t - BEFORE_T - COLUMN_STAGGER[0][k]) / 0.26)
            if a <= 0:
                continue
            sprite, _pad = BEFORE_SPRITES[k]
            s = 1 + (0.10 * math.sin(math.pi * clamp01((t - BEFORE_T - COLUMN_STAGGER[0][k]) / 0.34)) if k == 2 else 0.0)   # what is left pops
            put(layer, scaled(sprite, s), COL_L + dx, ROW_Y[COLUMN_ROWS[k - 1]] + 14 * (1 - a), a * p1)
        ba = smooth((t - BRIDGE_T) / 0.3)                  # what the boost is assumed to bring
        if ba > 0:
            d.rounded_rectangle((BRIDGE_BOX[0] + dx, BRIDGE_BOX[1], BRIDGE_BOX[2] + dx, BRIDGE_BOX[3]), radius=28,
                                fill=(40, 60, 30, int(255 * ba * p1)))
            s = (0.8 + 0.2 * pop(clamp01((t - BRIDGE_T) / 0.3))) * (1 + bump(t, BRIDGE2_T - 0.36, dur=0.36, amp=0.07))   # it swells again before line 2
            put(layer, scaled(BRIDGE_NOTE, s), BRIDGE_NOTE_X + dx, BRIDGE_NOTE_Y, ba * p1)
            put(layer, scaled(BRIDGE_T1, s), BRIDGE_T1_X + dx + _t1_off * (1 - s), BRIDGE_T1_Y, ba * p1)
            b2 = smooth((t - BRIDGE2_T) / 0.26)
            if b2 > 0:                                    # "আরও ৩টি অর্ডার", a moment later
                s2 = (0.8 + 0.2 * pop(clamp01((t - BRIDGE2_T) / 0.28))) * (1 + bump(t, BRIDGE2_T + 0.22, dur=0.30, amp=0.05))   # it settles as the orders come
                put(layer, scaled(BRIDGE_L2, s2), BRIDGE_L2_X + dx + _l2_off * (1 - s2), BRIDGE_L2_Y, b2 * p1)
            for i in range(3):                            # the three orders, one after the other
                k = clamp01((t - BAGS_T[i]) / 0.21)
                if k > 0:
                    hop = math.sin(math.pi * clamp01((t - BAGS_HOP_T[i]) / BAGS_HOP_DUR)) if t > BAGS_HOP_T[i] else 0.0
                    put(layer, scaled(BAG_ICON, 0.6 + 0.4 * pop(k)), COL_R + dx + (i - 1) * BAG_GAP, BAGS_Y - 14 * hop, clamp01(k * 3) * p1)
    p2 = smooth((t - PART2_T) / 0.26)                      # ... and part 2 comes in
    if p2 > 0:
        dx = 70 * (1 - p2)
        a = smooth((t - AFTER_T) / 0.24)
        put(layer, AFTER_SPRITES[0][0], COL_L + dx, ROW_Y["head"] + 14 * (1 - a), a)
        for k in (1, 2, 3):
            a = smooth((t - AFTER_T - COLUMN_STAGGER[1][k]) / 0.24)
            if a <= 0:
                continue
            sprite, _pad = AFTER_SPRITES[k]
            s = 1 + (0.10 * math.sin(math.pi * clamp01((t - AFTER_T - COLUMN_STAGGER[1][k]) / 0.34)) if k == 2 else 0.0)
            put(layer, scaled(sprite, s), COL_L + dx, ROW_Y[COLUMN_ROWS[k - 1]] + 14 * (1 - a), a)
        a = smooth((t - BANNER_T) / 0.26)                  # ৳140 more
        if a > 0:
            s = (0.8 + 0.2 * pop(clamp01((t - BANNER_T) / 0.32))) * (1 + bump(t, BANNER_PULSE_T, dur=0.60, amp=0.08))
            put(layer, scaled(shine(BANNER, (t - BANNER_SHINE_T) / BANNER_SHINE_DUR), s), COL_R + dx, ROW_MID + 12 * (1 - a), a)
    fa = smooth((t - FOOT_T) / 0.3)                        # the costs that this example does not count
    if fa > 0:
        put(layer, FOOT_ICON, FOOT_ICON_X, FOOT_Y, fa)
        put(layer, FOOT_TEXT, FOOT_TEXT_CX, FOOT_Y, fa)
    return layer


def scene_boost(t, shots):
    """“শুধু বেশি অর্ডার আসা পোস্টেই ১০০ টাকা দিয়ে বুস্ট করতাম। ধরা যাক, বুস্টে আরও তিনটি অর্ডার এলে ১৪০ টাকা বেশি থাকে।”
    - step 1: the three posts go out one by one and their confirmed orders rise as bars (sample
    numbers); step 2: the one with the most orders is picked and the 100 taka goes to it; step 3:
    the chart leaves and a sample calculation, in a half-height card, shows first what there is
    before the boost and then what there is after it."""
    img = background(t, "boost")
    ca = 1 - smooth((t - CALC_T) / 0.28)                      # the chart leaves as the calculation comes
    if ca > 0:
        ta = smooth(t / 0.3)
        put(img, CHART_TITLE, X0 - _CHART_TITLE_PAD + CHART_TITLE.width / 2, TITLE_Y, ta * ca)
        put(img, SAMPLE_TAG, X1 - SAMPLE_TAG.width / 2, TITLE_Y, ta * ca)
        img.alpha_composite(faded(chart_layer(t), ca), (0, -round(50 * (1 - ca))))
    ka = smooth((t - CALC_T - 0.08) / 0.32)
    if ka > 0:
        put(img, SELECTED_LABEL, X0 + SELECTED_LABEL.width / 2, CALC_TITLE_Y, ka)                # the same post as in the chart
        put(img, CALC_TITLE, X0 + SELECTED_LABEL.width + 20 - _CALC_TITLE_PAD + CALC_TITLE.width / 2, CALC_TITLE_Y, ka)
        img.alpha_composite(faded(calc_layer(t), ka), (0, round(50 * (1 - ka))))

    k = smooth(t / DISSOLVE_T)                                # ... out of the last frame of the screen scene
    if k < 1 and shots is not None:
        put(img, screen_last_frame(shots), W / 2, H / 2, 1 - k)
    return img


# ----------------------------------------------------------------------------- ask (16.8-21.4 s)
ASK_SCALE = 0.88                       # the hook's own "১০০ টাকা?" at 88 %, so that the end card can grow back into it
ASK_BIG_Y, ASK_Q_Y = 395, 575
ASK_Q = text_sprite("তুমি কোনটা করতে?", 104, WHITE, "semibold")[0]
ASK_ROW_Y = (752, 908, 1064)
ASK_ROWS = [make_chip(f"{n} {label}", 96, fg, bg, border, pad_x=56, h=140, w=520)
            for (n, label), (fg, bg, border) in zip(OPTIONS, OPTION_STYLES)]
ASK_CTA_Y = 1245
# The voice (line 6, 0.10 s into the scene, 3.79 s) says "তুমি কোনটা করতে?" 0.03-1.03 s,
# "এক" 1.28-1.50, "দুই" 1.75-2.10, "বা তিন" 2.35-2.85, "কমেন্টে বলো" 3.10-3.73 s.
ASK_T = VOICE_T["ask"][0]               # the question
ASK_ROW_T = (ASK_T + 0.25, ASK_T + 0.40, ASK_T + 0.55)     # the three options, with the question
ASK_BTN_T = ASK_T + 1.05                # the button arrives as the question ends
ASK_COUNT_T = (ASK_T + 1.28, ASK_T + 1.75, ASK_T + 2.60)   # each option pulses as it is counted
ASK_BTN_PULSE_T = ASK_T + 3.10          # ... and the button as the voice says "কমেন্টে বলো"
# The loop: with the last chord the picture returns to the first frame of the hook.
ASK_DUR = dict(SCENES)["ask"]
LOOP_T0 = MUSIC_HIT - START["ask"]      # 4.05
LOOP_LAST = ASK_DUR - 1 / FPS           # the last frame of the video


def make_cta(lit=0):
    """The one call to action: a lime pill with a comment bubble whose three dots take turns."""
    mask, (left, top, right, bottom) = ink_text("১, ২ বা ৩ কমেন্টে বলো", 64, "bold")
    h = 110
    icon_w = 76
    w = right - left + icon_w + 18 + 84
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=LIME + (255,))
    x0, y0, x1, y1 = 40, (h - 56) // 2, 40 + icon_w, (h + 56) // 2 - 8       # the bubble
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=BG + (255,))
    d.polygon(((x0 + 14, y1 - 3), (x0 + 38, y1 - 3), (x0 + 12, y1 + 16)), fill=BG + (255,))
    for k in (-1, 0, 1):
        r = 7 if k == lit - 1 else 5                              # one dot is lit at a time
        cx, cy = x0 + icon_w / 2 + k * 17, (y0 + y1) / 2
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
    s.paste(Image.new("RGBA", mask.size, BG + (255,)), (40 + icon_w + 18 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


ASK_CTA = [make_cta(lit) for lit in range(4)]


def scene_ask(t):
    """“তুমি কোনটা করতে? এক, দুই বা তিন কমেন্টে বলো।” - the question, the three options of the hook,
    then the button as the question ends. The options pulse as the voice counts them, and the
    button's dots take turns. With the last chord everything but “১০০ টাকা?” leaves, the dot grid
    of the hook comes back and “১০০ টাকা?” moves to where the hook starts: the last frame is the
    first frame of the hook, so the Short loops without a jump."""
    k_out = smooth((t - LOOP_T0) / 0.20)                    # the question, the options and the button leave ...
    k_move = ease_io((t - LOOP_T0 - 0.08) / 0.40)           # ... the 100 taka goes back to the first frame's place (in time)
    k_bg = smooth((t - LOOP_T0) / 0.40)
    if k_bg > 0:                                            # the soft light gives way to the hook's dot grid
        img = background(t, "plain")
        if k_bg < 1:
            img.alpha_composite(faded(_GLOW, 1 - k_bg))
        img.alpha_composite(_dots_layer(int(((t - ASK_DUR) * 30) % 84), k_bg))   # one step before the hook's own grid
    else:
        img = background(t, "glow")
    s = lerp(ASK_SCALE, 1.0, k_move)
    big_y = lerp(ASK_BIG_Y, BIG_Y + HEAD_RISE, k_move)
    a = ease_out(t / 0.25)                                  # the 100 taka is whole on the first frame; it only settles
    put_big(img, s, big_y + 24 * (1 - a), 3 * math.sin(math.tau * t / 1.3) * (1 - k_move))
    la = 0.80 * smooth((t - LOOP_T0 - 0.24) / (LOOP_LAST - LOOP_T0 - 0.24))
    if la > 0:                                              # the hook's first line comes down with the 100 taka, above it
        put(img, HOOK_L1, CX, big_y - (BIG_Y - L1_Y), la)   # ... at the opacity the hook starts with
    stay = 1 - k_out
    if stay <= 0:
        return img
    k = clamp01((t - ASK_T) / 0.30)                        # the question, with a small pop
    if k > 0:
        put(img, scaled(ASK_Q, 0.86 + 0.14 * pop(k)), CX, ASK_Q_Y, clamp01(k * 3) * stay)
    for i in range(3):                                     # the three options
        k = clamp01((t - ASK_ROW_T[i]) / 0.30)
        if k > 0:
            s = (0.7 + 0.3 * pop(k)) * (1 + bump(t, ASK_COUNT_T[i], dur=0.36, amp=0.08))
            put(img, scaled(ASK_ROWS[i], s), CX, ASK_ROW_Y[i], clamp01(k * 3) * stay)
    k = clamp01((t - ASK_BTN_T) / 0.32)                    # the button
    if k > 0:
        pulse = (1 + bump(t, ASK_BTN_T + 0.34, dur=0.40, amp=0.10) + bump(t, ASK_BTN_PULSE_T, dur=0.40, amp=0.08)
                 + bump(t, ASK_BTN_PULSE_T + 0.42, dur=0.40, amp=0.08))
        cta = ASK_CTA[1 + int(t * 3.2) % 3]                # the dots in the bubble take turns
        put(img, scaled(cta, (0.7 + 0.3 * pop(k)) * pulse), CX, ASK_CTA_Y + 24 * (1 - smooth(k)), clamp01(k * 3) * stay)
        tr = (t - ASK_BTN_T) / 0.5                         # a tap on the button
        if 0 < tr < 1:
            fx, fd = new_layer()
            c, r = ASK_CTA[0], 10 + 70 * tr
            fd.rounded_rectangle((CX - c.width / 2 - r, ASK_CTA_Y - c.height / 2 - r * 0.5, CX + c.width / 2 + r, ASK_CTA_Y + c.height / 2 + r * 0.5),
                                 radius=c.height / 2 + r * 0.5, outline=WHITE + (int(200 * (1 - tr)),), width=6)
            img.alpha_composite(fx)
    return img


# ----------------------------------------------------------------------------- assembly
def draw_caption(img, text, cy=CAPTION_CY, alpha=1.0):
    """The voice line under the scene: white text with a soft shadow, no box."""
    if alpha <= 0.004:
        return img
    mask, (left, top, right, bottom) = ink_text(text, CAPTION_SIZE, "semibold")
    x, y = int(CX - (right - left) / 2) - left, cy - (bottom - top) // 2 - top
    glow = mask.filter(ImageFilter.GaussianBlur(8))
    if alpha < 0.999:
        glow = glow.point(lambda v: int(v * alpha))
        mask = mask.point(lambda v: int(v * alpha))
    img.paste(Image.new("RGBA", mask.size, (2, 6, 12, 215)), (x + 2, y + 5), glow)
    img.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (x, y), mask)
    return img


# (start time in the scene, text): one line at a time, the second half of a sentence when the
# voice reaches it. The hook and the closing question need none: their text is on screen.
CAPTIONS = {
    "screen": ((-1.0, "আগে AI দিয়ে ফ্রি পোস্ট করে"), (VOICE_T["screen"][0] + 2.28, "পরীক্ষা করতাম।")),
    "boost": ((-1.0, "শুধু বেশি অর্ডার আসা পোস্টেই"), (VOICE_T["boost"][0] + 1.42, "১০০ টাকা দিয়ে বুস্ট করতাম।"),
              (VOICE_T["boost"][1], "ধরা যাক, বুস্টে আরও তিনটি অর্ডার এলে"), (VOICE_T["boost"][1] + 3.10, "১৪০ টাকা বেশি থাকে।")),
}


def draw_captions(img, caps, t, prev=None):
    """The caption of the moment; a change of line is a 0.12 s crossfade, also across a scene cut."""
    idx = max(i for i, (t0, _) in enumerate(caps) if t >= t0)
    a = smooth((t - caps[idx][0]) / 0.12) if idx > 0 else (smooth(t / 0.12) if prev else 1.0)
    if a < 1:
        img = draw_caption(img, caps[idx - 1][1] if idx > 0 else prev, CAPTION_CY, 1 - a)
    return draw_caption(img, caps[idx][1], CAPTION_CY, a), caps[idx][1]


def frames(mode):
    shots = load_screen() if mode == "draft" else None
    if mode == "hook":
        plan = [("hook", dict(SCENES)["hook"])]
    elif mode == "2d":
        plan = [(name, dur) for name, dur in SCENES if name != "screen"]
    else:
        plan = list(SCENES)
    prev_cap = None
    for name, dur in plan:
        caps = CAPTIONS.get(name, ()) if mode == "draft" else ()
        for i in range(round(FPS * dur)):
            t = i / FPS
            if name == "hook":
                img = scene_hook(t)
            elif name == "screen":
                img = scene_screen(t, shots)
            elif name == "boost":
                img = scene_boost(t, shots)
            else:
                img = scene_ask(t)
            if caps:
                img, prev_cap = draw_captions(img, caps, t, prev_cap)
            else:
                prev_cap = None
            yield img.convert("RGB")


def encode(frame_iter, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # YouTube's recommended upload bitrate for 1080p SDR at 30 fps is 8 Mbps, with a closed GOP of half
    # the frame rate. A flat 2D picture needs only about 4.6 Mbps even at near-lossless quality (CRF 18
    # gave 0.9 Mbps), so the stream is padded to a constant 8 Mbps to match the recommendation.
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:", "-an", "-c:v", "libx264", "-preset", "slow",
           "-b:v", "8M", "-maxrate", "8M", "-bufsize", "16M", "-x264-params", "nal-hrd=cbr",
           "-g", str(FPS // 2), "-keyint_min", str(FPS // 2), "-sc_threshold", "0",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for frame in frame_iter:
            proc.stdin.write(frame.tobytes())
            n += 1
    except BrokenPipeError:
        proc.stdin.close()
        raise RuntimeError("FFmpeg video stream বন্ধ হয়ে গেছে।")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    code = proc.wait()
    if code:
        raise RuntimeError(f"FFmpeg ব্যর্চ হয়েছে (exit {code}); ফাইল-পাথ পরীক্ষা করুন।")
    print(f"Rendered {output} ({W}x{H}, {FPS} fps, {n} frames, {n / FPS:.1f}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only-2d", action="store_true", help="Render only the 2D scenes, without captions.")
    p.add_argument("--only-hook", action="store_true", help="Render only the 4.6 s hook.")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    out_dir = ROOT.parent / "outputs"
    if args.only_hook:
        output = args.output or out_dir / "hook_100taka_2d.mp4"
        encode(frames("hook"), output.resolve())
    elif args.only_2d:
        output = args.output or out_dir / "short_100taka_2d.mp4"
        encode(frames("2d"), output.resolve())
    else:
        output = args.output or out_dir / "short_100taka_draft.mp4"
        encode(frames("draft"), output.resolve())


if __name__ == "__main__":
    main()

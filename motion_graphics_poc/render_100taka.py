#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: hook, spend, AI-chat screen, results and closing question.

Timeline (22.4 s, see timeline.py): hook 3.1 s | spend 2.3 s | screen 4.4 s | boost 7.2 s | ask 5.4 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the 2D scenes only, no captions, no chat scene
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 3.1 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264 at 8 Mbps (YouTube's recommended upload bitrate for 1080p30),
no audio; the voice is mixed by mix_100taka_tts.py.

What the viewer sees (twelfth pass, eleventh review):

* Three colours on dark navy throughout: lime for what matters, cyan for the second voice, white
  for text. No other accent colour is used.
* Hook: the 100-taka card turns to face the viewer, settles, and its number grows into the
  headline "১০০ টাকা?" - the card and the headline are never on screen as two copies.
* Spend: the boost button is crossed out and the card drops into a pocket that opens and closes.
* Screen: the prompt is typed (product, price, shop and address stay on screen), it is sent, and
  the three posts arrive one by one, each in its own layout: post 1 with the product photo, post 2
  around its price, post 3 around the shop's address.
* Boost: first the three posts go out one by one and their results rise as bars from the baseline,
  then post 1 is picked (lime frame and check mark; the other two stay readable), then the chart
  leaves and the sample calculation takes its place, each amount deducted in turn.
* Ask: the whole question and the comment button appear together and stay to the end.

The text is one family in two weights (type_bn.py). The prompt and the three posts are the user's
own AI-chat text (assets/screen/chat_prompt.png is the screenshot), re-typeset so that it can be
read on a phone; the square brackets around the product, the price and the shop are left out, as
before. Post 2 has one sentence that is not in the AI's answer ("অর্ডার করতে ইনবক্স করুন।"); the
reviewer asked for it and the user approved it on 2026-12-07.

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
from timeline import DURATION, SCENES, VOICE_START  # noqa: E402
from render_short import BG, CYAN, LIME, MUTED, PANEL, PANEL2, WHITE, pop, smooth  # noqa: E402
from type_bn import (baseline_in_mask, draw_text, draw_text_left, ease_out, ink_box, ink_text, measure,  # noqa: E402
                     paste_centered, pill_sprite, shaped_mask, sprite_baseline, text_fit, text_sprite)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
SOFT = (214, 224, 234)                 # white at medium brightness, for text that is not the point
EDGE = (46, 77, 91)                    # hairlines and quiet outlines
DIM_LIME = tuple(round(LIME[i] * 0.80 + BG[i] * 0.20) for i in range(3))   # the other bars: calmer, still clear
CAPTION_SIZE, CAPTION_CY = 46, 1385    # the voice line sits under the scene, inside the safe area
CAPTION_CY_SCREEN = 1420               # the chat card is taller, so its caption sits a little lower
# YouTube Shorts covers the top ~10% and the bottom ~20% of the frame with its own interface, so
# everything that matters stays between y = 190 and y = 1470.

CAP_SPEND = "আমি হলে এখনই খরচ করতাম না।"
CAP_SCREEN = "AI দিয়ে দোকানের জন্য তিনটি পোস্ট\nবিনা খরচে তৈরি করতাম।"


def _starts():
    t, out = 0.0, {}
    for name, dur in SCENES:
        out[name] = round(t, 3)
        t += dur
    return out


START = _starts()
VOICE_T = {name: round(VOICE_START[i] - START[name], 3) for i, name in enumerate(("hook", "spend", "screen", "boost", "ask"))}
# (start time in the scene, text): the second half of the sentence starts when the voice reaches the comma
CAP_BOOST = ((0.0, "যে পোস্টে বেশি অর্ডার আসে এবং\nপ্রাথমিক হিসাবেও লাভের সুযোগ থাকে,"),
             (VOICE_T["boost"] + 3.70, "১০০ টাকা শুধু সেটিতেই\nবুস্ট করতাম।"))

_TOP = np.array((9, 20, 35), dtype=float)
_BOTTOM = np.array((5, 11, 22), dtype=float)
_RAMP = np.linspace(0, 1, H)[:, None, None]
_GRADIENT = np.repeat((_TOP * (1 - _RAMP) + _BOTTOM * _RAMP).astype(np.uint8), W, axis=1)


def _glow_layer():
    """A soft light behind the closing question (used instead of the dot grid)."""
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / 780.0, (yy - 940) / 900.0)
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    layer[..., 0], layer[..., 1], layer[..., 2] = 58, 132, 120
    layer[..., 3] = (np.clip(1 - r, 0, 1) ** 2 * 74).astype(np.uint8)
    return Image.fromarray(layer, "RGBA")


_GLOW = _glow_layer()


def clamp01(x):
    return max(0.0, min(1.0, x))


def ease_io(x):
    """0 -> 1 slowly at both ends (cubic)."""
    x = clamp01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def bump(t, t0, dur=0.36, amp=0.09):
    """Scale factor 1 -> 1 + amp -> 1 between t0 and t0 + dur."""
    k = (t - t0) / dur
    return amp * math.sin(math.pi * k) if 0 < k < 1 else 0.0


def background(t, style="plain"):
    """The dark gradient. "dots" adds the slowly drifting dot grid (the hook only), "glow" a soft
    light behind the closing question."""
    img = Image.fromarray(_GRADIENT, "RGB").convert("RGBA")
    if style == "dots":
        d = ImageDraw.Draw(img, "RGBA")
        offset = int((t * 30) % 84)
        for y in range(180 + offset, H, 84):
            for x in range(40, W, 84):
                d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(19, 36, 54, 255))
    elif style == "glow":
        img.alpha_composite(_GLOW)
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


def mix(c1, c2, k):
    """A colour between c1 and c2 (k = 0 .. 1)."""
    return tuple(round(c1[i] + (c2[i] - c1[i]) * k) for i in range(3))


def bn(n):
    """A number in Bengali digits."""
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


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
def note_sprite(size):
    """The whole card: its frame and its number."""
    s = note_frame(size / NOTE_BASE).copy()
    num = note_number(size)
    s.alpha_composite(num, ((s.width - num.width) // 2, (s.height - num.height) // 2))
    return s


def draw_note(img, cx, cy, size, tilt=0.0, alpha=1.0):
    put(img, rotated(note_sprite(size), tilt), cx, cy, alpha)


# ----------------------------------------------------------------------------- hook (0-3.1 s)
def mark_cx(ink_right, sprite, pad, mask, gap):
    """Centre x for a "?" sprite so that its ink starts `gap` px after the ink of the word before it."""
    left, _top, _right, _bottom = ink_box(mask)
    return ink_right + gap - left - pad + sprite.width / 2


MARK_GAP = 16            # space between the ink of a word and its "?" (the review asked for a tight "টাকা?")
L1_Y, BIG_Y, Q_Y, CHIPS_Y = 600, 860, 1130, 1400
BIG_SIZE, MARK_SIZE = 216, 204
HOOK_L1 = text_sprite("ডিজিটাল মার্কেটিংয়ে", 104, CYAN, "bold")[0]
HOOK_BIG, _BIG_PAD = text_sprite("১০০ টাকা", BIG_SIZE, LIME, "bold")
HOOK_MARK, _HOOK_MARK_PAD = text_sprite("?", MARK_SIZE, LIME, "bold")
_big_mask = shaped_mask("১০০ টাকা", BIG_SIZE, "bold")
_b0, _btop, _b1, _bbot = ink_box(_big_mask)
_w100 = measure("১০০", BIG_SIZE, "bold")[0]                    # the "১০০" is the left part of the headline
_after = np.where(np.asarray(_big_mask)[:, _b0 + _w100:].max(axis=0) > 0)[0]
_split = _b0 + _w100 + int(_after[0]) // 2                     # a column in the gap between the two words
HOOK_BIG_TAKA = HOOK_BIG.crop((_split + _BIG_PAD, 0, HOOK_BIG.width, HOOK_BIG.height))
BIG_TOTAL = (_b1 - _b0) + MARK_GAP + measure("?", MARK_SIZE, "bold")[0]   # centred by what is drawn
BIG_X0 = (W - BIG_TOTAL) / 2                                  # left edge of the ink of "১০০ টাকা"
BIG_CX = BIG_X0 - _b0 + _big_mask.width / 2
BIG_TAKA_CX = BIG_X0 - _b0 + _split + HOOK_BIG_TAKA.width / 2
BIG_MARK_CX = mark_cx(BIG_X0 + (_b1 - _b0), HOOK_MARK, _HOOK_MARK_PAD, shaped_mask("?", MARK_SIZE, "bold"), MARK_GAP)
BIG_BASELINE = sprite_baseline("১০০ টাকা", BIG_SIZE, _BIG_PAD)            # row of the baseline inside HOOK_BIG
_MARK_BASELINE = sprite_baseline("?", MARK_SIZE, _HOOK_MARK_PAD)
BIG_MARK_CY = BIG_Y - HOOK_BIG.height / 2 + BIG_BASELINE - (_MARK_BASELINE - HOOK_MARK.height / 2)
# Where the centre of the "১০০" of the headline is: the card's number ends up exactly there.
_cols100 = np.where(np.asarray(_big_mask)[:, _b0:_b0 + _w100].max(axis=0) > 0)[0]
_rows = np.where(np.asarray(_big_mask)[:, _b0:_b0 + _w100].max(axis=1) > 0)[0]
X100 = BIG_X0 + (int(_cols100[0]) + int(_cols100[-1]) + 1) / 2
Y100 = BIG_Y - HOOK_BIG.height / 2 + (int(_rows[0]) + int(_rows[-1]) + 1) / 2 - _btop + _BIG_PAD

Q_SIZE, Q_CX, Q_GAP = 132, 510, 32
Q_WORDS = ("তুমি", "কী", "করবে")
_q_masks = [shaped_mask(w, Q_SIZE, "bold") for w in Q_WORDS]
_q_sprites = [text_sprite(w, Q_SIZE, WHITE, "bold")[0] for w in Q_WORDS]
_Q_WORD_BASELINE = sprite_baseline(Q_WORDS[0], Q_SIZE, text_sprite(Q_WORDS[0], Q_SIZE, WHITE, "bold")[1])
_q_b = [ink_box(m) for m in _q_masks]
_q_h = _q_masks[0].height
Q_MARK_SIZE = 200
Q_MARK, _Q_MARK_PAD = text_sprite("?", Q_MARK_SIZE, LIME, "bold")
_qm_mask = shaped_mask("?", Q_MARK_SIZE, "bold")
_qm0, _, _qm1, _ = ink_box(_qm_mask)
Q_INK_W = (sum(b - a for a, _, b, _ in _q_b)
           + sum((_q_masks[i].width - _q_b[i][2]) + Q_GAP + _q_b[i + 1][0] for i in range(2))
           + MARK_GAP + (_qm1 - _qm0))
Q_X0 = Q_CX - Q_INK_W / 2                            # left edge of the ink of "তুমি"
Q_MASK_X0 = Q_X0 - _q_b[0][0]                        # left edge of the first word's mask
Q_WORD_CX = [Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:i]) + _q_masks[i].width / 2 for i in range(3)]
_q_last_left = Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:2])
Q_MARK_CX = mark_cx(_q_last_left + _q_b[2][2], Q_MARK, _Q_MARK_PAD, _qm_mask, MARK_GAP)
_Q_MARK_BASELINE = sprite_baseline("?", Q_MARK_SIZE, _Q_MARK_PAD)
Q_MARK_CY = Q_Y + _Q_WORD_BASELINE - (_Q_MARK_BASELINE - Q_MARK.height / 2)   # same baseline as the words

# The three ways to spend the money: lime for the one the video is about, cyan for the others.
HOOK_CHIPS = [pill_sprite("বুস্ট", 58, BG, LIME + (255,), None, pad_x=40, pad_y=14),
              pill_sprite("পোস্ট", 58, BG, CYAN + (255,), None, pad_x=40, pad_y=14),
              pill_sprite("অ্যাড", 58, CYAN, (12, 26, 40, 255), CYAN, pad_x=40, pad_y=14)]
_chip_gap = 34
_chip_x = (W - sum(c.width for c in HOOK_CHIPS) - _chip_gap * 2) / 2
HOOK_CHIP_X = [_chip_x + sum(c.width + _chip_gap for c in HOOK_CHIPS[:i]) + HOOK_CHIPS[i].width / 2 for i in range(3)]

# The voice (line 1, 2.86 s) says "ডিজিটাল মার্কেটিংয়ে" 0.03-1.2 s, "১০০ টাকা?" 1.3-2.0 s and
# "তুমি কী করবে?" 2.14-2.89 s.
SPIN_T = 0.60                       # the card has turned to face the viewer by now
CARD_NUM = 178                      # the number on the card at rest (the card is 2.4x the base drawing)
MERGE_T, MERGE_DUR = 1.25, 0.45     # ... and from here its number grows into the headline
Q_T = (1.85, 1.95, 2.05, 2.15)      # তুমি, কী, করবে, ?
CHIP_T = (2.10, 2.20, 2.30)


def hook_card(t):
    """(cx, cy, number size, tilt, flip, frame alpha) of the 100-taka card."""
    u = clamp01(t / SPIN_T)
    e = 1 - (1 - u) ** 3
    flip = math.cos(math.radians(52) * (1 - e))          # the card turns to face the viewer ...
    tilt = -17 + 12 * e                                   # ... and settles at -5 degrees
    num = CARD_NUM * (0.90 + 0.10 * e)
    cx, cy = W / 2, BIG_Y + 26 * (1 - e)
    if t > SPIN_T:
        w = t - SPIN_T
        tilt += 1.6 * math.sin(math.tau * w / 2.4)
        cy += 7 * math.sin(math.tau * w / 2.0)
    k = ease_io((t - MERGE_T) / MERGE_DUR)               # the number grows into the headline's "১০০"
    if k > 0:
        num = CARD_NUM + (BIG_SIZE - CARD_NUM) * k
        cx += (X100 - cx) * k
        cy += (Y100 - cy) * k
        tilt *= 1 - k
    return cx, cy, int(round(num)), tilt, flip, 1 - smooth((k - 0.10) / 0.55)


def scene_hook(t):
    """“ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? তুমি কী করবে?” - the card turns in, settles, and becomes the
    headline; then the question and the three options."""
    img = background(t, "dots")
    put(img, scaled(HOOK_L1, 1 + bump(t, 0.12, amp=0.05)), W / 2, L1_Y)

    cx, cy, num, tilt, flip, fa = hook_card(t)
    if fa > 0.004:
        frame = rotated(faded(note_frame(num / NOTE_BASE), fa), tilt)
        if flip < 0.999:
            frame = frame.resize((max(1, round(frame.width * abs(flip))), frame.height), Image.LANCZOS)
        put(img, frame, cx, cy)
    if flip > 0.05:
        number = rotated(note_number(num), tilt)
        if flip < 0.999:
            number = number.resize((max(1, round(number.width * flip)), number.height), Image.LANCZOS)
        put(img, number, cx, cy)
    k = smooth((t - MERGE_T - 0.20) / 0.30)              # "টাকা?" joins the number that has just arrived
    if k > 0:
        put(img, HOOK_BIG_TAKA, BIG_TAKA_CX + 46 * (1 - k), BIG_Y, k)
        put(img, rotated(HOOK_MARK, 3 * math.sin(math.tau * t / 1.3)), BIG_MARK_CX + 46 * (1 - k), BIG_MARK_CY, k)

    for i, sprite in enumerate(_q_sprites):              # the question, word by word
        a = clamp01((t - Q_T[i]) / 0.12)
        if a > 0:
            put(img, scaled(sprite, 0.7 + 0.3 * pop(clamp01((t - Q_T[i]) / 0.26))), Q_WORD_CX[i], Q_Y + _q_h / 2, a)
    a = clamp01((t - Q_T[3]) / 0.12)
    if a > 0:
        put(img, scaled(rotated(Q_MARK, 4 * math.sin(math.tau * t / 1.1 + 1.0)), 0.7 + 0.3 * pop(clamp01((t - Q_T[3]) / 0.26))),
            Q_MARK_CX, Q_MARK_CY, a)
    for i, chip in enumerate(HOOK_CHIPS):
        k = pop(clamp01((t - CHIP_T[i]) / 0.26))
        if k > 0:
            put(img, scaled(chip, k), HOOK_CHIP_X[i], CHIPS_Y + 5 * math.sin(math.tau * t / 1.4 - i * 0.9))
    return img


# ----------------------------------------------------------------------------- spend (3.1-5.4 s)
BTN_Y = 360
NOTE_SIZE = 128                                   # the card: 1.73x the base drawing (519 x 259)
NOTE_Y0, NOTE_Y1 = 610, 1035                     # ... from above the pocket to inside it
PK_X, PK_W = 170, 740
PK_TOP, PK_BOT = 900, 1320                       # the front panel of the pocket
HINGE_Y = PK_TOP - 50                            # the flap is attached here
FLAP_H = 150
SP_CROSS_T, SP_CROSS_DUR = 0.30, 0.32            # the voice: "আমি হলে" 0.0-0.6 s, "এখনই খরচ করতাম না" 0.6-2.1 s
SP_OPEN_T, SP_OPEN_DUR = 0.55, 0.30              # the pocket opens ...
SP_DROP_T, SP_DROP_END = 0.80, 1.50              # ... the card goes in ...
SP_CLOSE_T, SP_CLOSE_DUR = 1.50, 0.30            # ... and the pocket closes
SP_SAVED_T = 1.74


def make_boost(label="বুস্ট", size=66, fill=LIME, fg=BG):
    mask, (left, top, right, bottom) = ink_text(label, size, "bold")
    px, py = int(size * 1.15), int(size * 0.40)
    w, h = right - left + px * 2, bottom - top + py * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill + (255,))
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), (px - left, py - top), mask)
    return s


def make_pocket():
    """A pocket: the back is its inside, the front panel hides whatever is put in, and the flap
    closes over the opening."""
    back = Image.new("RGBA", (PK_W, PK_BOT - HINGE_Y), (0, 0, 0, 0))
    ImageDraw.Draw(back).rounded_rectangle((0, 0, PK_W - 1, PK_BOT - HINGE_Y - 1), radius=52,
                                           fill=(9, 19, 32, 255), outline=EDGE + (255,), width=3)
    front = Image.new("RGBA", (PK_W, PK_BOT - PK_TOP), (0, 0, 0, 0))
    d = ImageDraw.Draw(front)
    d.rounded_rectangle((0, 0, PK_W - 1, PK_BOT - PK_TOP - 1), radius=52, fill=PANEL2 + (255,),
                        outline=(64, 96, 118, 255), width=4)
    for x in range(48, PK_W - 60, 30):                  # the stitch line under the opening
        d.line((x, 46, x + 16, 46), fill=(120, 150, 170, 255), width=3)
    flap = Image.new("RGBA", (PK_W, FLAP_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(flap)
    d.rounded_rectangle((0, 0, PK_W - 1, FLAP_H - 1), radius=40, fill=(27, 54, 80, 255),
                        outline=(64, 96, 118, 255), width=4)
    d.ellipse((PK_W / 2 - 14, FLAP_H - 54, PK_W / 2 + 14, FLAP_H - 26), fill=LIME + (255,))   # the snap
    return back, front, flap


BOOST = scaled(make_boost(), 1.3)
BOOST_OFF = scaled(make_boost(fill=(58, 70, 86), fg=(150, 160, 175)), 1.3)
POCKET_BACK, POCKET_FRONT, POCKET_FLAP = make_pocket()


def flap_angle(t):
    """0 degrees = closed (the flap hangs over the front), 180 = open (it stands up behind)."""
    if t < SP_OPEN_T:
        return 0.0
    if t < SP_CLOSE_T:
        return 180.0 * smooth((t - SP_OPEN_T) / SP_OPEN_DUR)
    return 180.0 * (1 - smooth((t - SP_CLOSE_T) / SP_CLOSE_DUR))


def draw_flap(img, c):
    """The flap at cos(angle) = c: drawn downwards when c > 0, upwards when c < 0."""
    h = round(FLAP_H * abs(c))
    if h < 4:
        return
    sprite = POCKET_FLAP if c > 0 else POCKET_FLAP.transpose(Image.FLIP_TOP_BOTTOM)
    img.alpha_composite(sprite.resize((PK_W, h), Image.LANCZOS), (PK_X, HINGE_Y if c > 0 else HINGE_Y - h))


def scene_spend(t):
    """“আমি হলে এখনই খরচ করতাম না।” - the boost button is crossed out, the card goes into the pocket."""
    img = background(t, "plain")
    c = math.cos(math.radians(flap_angle(t)))
    img.alpha_composite(POCKET_BACK, (PK_X, HINGE_Y))
    if c < 0:
        draw_flap(img, c)
    p = ease_io((t - SP_DROP_T) / (SP_DROP_END - SP_DROP_T))
    bob = 7 * math.sin(math.tau * t / 0.9) * (1 - p)          # the card floats until it drops
    draw_note(img, W / 2, NOTE_Y0 + (NOTE_Y1 - NOTE_Y0) * p + bob, NOTE_SIZE, tilt=-5 * (1 - p))
    img.alpha_composite(POCKET_FRONT, (PK_X, PK_TOP))
    if c > 0:
        draw_flap(img, c)

    crossed = t >= SP_CROSS_T + SP_CROSS_DUR
    put(img, scaled(BOOST if not crossed else BOOST_OFF, 0.8 + 0.2 * pop(clamp01(t / 0.24))), W / 2, BTN_Y)
    x0, y0, x1, y1 = W // 2 - 215, BTN_Y - 74, W // 2 + 215, BTN_Y + 74
    c1 = smooth((t - SP_CROSS_T) / (SP_CROSS_DUR / 2))
    c2 = smooth((t - SP_CROSS_T - SP_CROSS_DUR / 2) / (SP_CROSS_DUR / 2))
    if c1 > 0:
        d = ImageDraw.Draw(img)
        d.line((x0, y0, x0 + (x1 - x0) * c1, y0 + (y1 - y0) * c1), fill=WHITE + (255,), width=20)
        if c2 > 0:
            d.line((x1, y0, x1 + (x0 - x1) * c2, y0 + (y1 - y0) * c2), fill=WHITE + (255,), width=20)

    if t > SP_SAVED_T:                                         # ... and it is saved
        s = min(pop((t - SP_SAVED_T) / 0.3), 1.12)
        fx, fd = new_layer()
        cx, cy, r = 430, 1165, 34 * s
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
        fd.line([(cx - 15 * s, cy + 1 * s), (cx - 4 * s, cy + 13 * s), (cx + 17 * s, cy - 12 * s)],
                fill=BG + (255,), width=max(3, int(8 * s)), joint="curve")
        img.alpha_composite(fx)
        draw_text(img, "সঞ্চয়", 600, 1165 - 36, 72, LIME, 400, "bold")
    return img


# ----------------------------------------------------------------------------- screen (5.4-9.8 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PRODUCT_REAL = SCREEN_DIR / "product_real.jpg"            # the shop's own product photo, when it is added
PRODUCT_EXAMPLE = SCREEN_DIR / "product_example.jpg"      # AI-generated example photo (labelled on screen)
CARD_X, CARD_W, CARD_Y = 60, 960, 214
INNER_X, INNER_W = 24, 912                                # the posts and the prompt, inside the chat card
CHAT_BG = (33, 33, 33)
COMPOSER_BG = (27, 27, 27)
POST_BG = (21, 21, 23)
POST_EDGE = (72, 72, 78)
# The prompt as the user typed it; the square brackets around the product, the price and the shop are
# left out, as in the last cuts. The two instruction lines that follow in the screenshot
# ("প্রতিটি পোস্ট ২-৩ লাইনের হবে। ...") are not shown.
PROMPT_KEY = "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।"
PROMPT_INFO = ("পণ্য: handbag, দাম: 100 টাকা,", "দোকান: Rohan bag house,", "ঠিকানা: Muktagacha Mymensingh")
# The same words in the prompt bubble: two lines, cut into the facts the posts are built from.
# (text, the post that uses it or None, a space after it)
BUBBLE_SEGMENTS = (
    (("পণ্য: handbag", 0, False), (",", None, True), ("দাম: 100 টাকা", 1, False), (",", None, True),
     ("দোকান: Rohan bag house", 0, False), (",", None, False)),
    (("ঠিকানা: Muktagacha Mymensingh", 2, False),),
)


def _bubble_row_width(row, size):
    return sum(measure(text, size, "semibold")[0] + (round(size * 0.26) if space else 3) for text, _, space in row) - 3


BUBBLE_Y = 20
BUBBLE_KEY_SIZE = text_fit(PROMPT_KEY, INNER_W - 56, 44, "bold")
BUBBLE_INFO_SIZE = 38
while BUBBLE_INFO_SIZE > 28 and max(_bubble_row_width(r, BUBBLE_INFO_SIZE) for r in BUBBLE_SEGMENTS) > INNER_W - 56:
    BUBBLE_INFO_SIZE -= 1
BUBBLE_LINE = 1.62                                       # line height of the fact lines, in em
BUBBLE_H = round(22 + baseline_in_mask(BUBBLE_KEY_SIZE) + 22 + 2 * BUBBLE_LINE * BUBBLE_INFO_SIZE + 26)
COMP_Y, COMP_H = 290, 500                                # the composer box, before the prompt is sent
COMP_LINES = [(PROMPT_KEY, text_fit(PROMPT_KEY, INNER_W - 68, 46, "bold"), WHITE, "bold", 0.10, 0.60)] + [
    (line, text_fit(line, INNER_W - 68, 40, "semibold"), (236, 236, 236), "semibold", t0, t1)
    for line, t0, t1 in zip(PROMPT_INFO, (0.62, 0.86, 1.04), (0.84, 1.02, 1.22))]
SEND_T, MORPH_DUR = 1.30, 0.30                           # the prompt is sent ...
POST_T = (1.72, 2.32, 2.92)                              # ... and the three posts arrive one by one
STATUS_Y = BUBBLE_Y + BUBBLE_H + 16
PHOTO_W, PHOTO_IMG_H, PHOTO_LABEL_H = 340, 239, 52       # the product photo of post 1 ...
PHOTO_H = PHOTO_IMG_H + PHOTO_LABEL_H                    # ... and the strip that labels the example
POST1_H, POST2_H, POST3_H = PHOTO_H + 32, 200, 204
POST_Y = (STATUS_Y + 62, STATUS_Y + 62 + POST1_H + 14, STATUS_Y + 62 + POST1_H + 14 + POST2_H + 14)
CARD_H = POST_Y[2] + POST3_H + 20
PHOTO_LABEL = "উদাহরণ ছবি · আসল পণ্য নয়"               # the note on the example photo
# The three posts are the AI's own answers to that prompt, as they are in the user's screenshots
# (Screenshot 2026-12-06 081736.png and 081746.png). The one exception is the call to action in
# post 2: "অর্ডার করতে ইনবক্স করুন।" is not in the AI's answer; the reviewer asked for it and the
# user approved it on 2026-12-07. (tag, headline, price line, shop with its address)
POSTS = (
    ("পোস্ট ১", "সুন্দর Handbag খুঁজছেন?", "আপনার পছন্দের Handbag মাত্র ১০০ টাকা!",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("পোস্ট ২", "আপনার প্রতিদিনের সঙ্গী হোক সুন্দর একটি Handbag!", "দাম মাত্র ১০০ টাকা। অর্ডার করতে ইনবক্স করুন।",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("পোস্ট ৩", "পছন্দের Handbag নিতে চলে আসুন আমাদের দোকানে!", "মূল্য: মাত্র ১০০ টাকা।",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
)
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 34, CYAN, (14, 30, 46, 245), EDGE)


def tag_sprite(text):
    return pill_sprite(text, 28, CYAN, (10, 12, 16, 240), CYAN, pad_x=18, pad_y=6)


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
    """The prompt as it stays on screen: the request, then the product, the price, the shop and the
    address. Returns (sprite, [(x0, x1, baseline row, post that uses this fact)])."""
    s = Image.new("RGBA", (INNER_W, BUBBLE_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, INNER_W - 1, BUBBLE_H - 1), radius=24, fill=(18, 18, 18, 255),
                                        outline=LIME + (255,), width=3)
    base = 22 + baseline_in_mask(BUBBLE_KEY_SIZE)
    draw_run(s, PROMPT_KEY, 28, base, BUBBLE_KEY_SIZE, WHITE, "bold")
    base += 22 + BUBBLE_LINE * BUBBLE_INFO_SIZE
    facts = []
    for row in BUBBLE_SEGMENTS:
        x = 28
        for text, post, space in row:
            x0 = x
            x = draw_run(s, text, x, base, BUBBLE_INFO_SIZE, WHITE if post is not None else SOFT, "semibold")
            if post is not None:
                facts.append((x0, x, base, post))
            x += round(BUBBLE_INFO_SIZE * 0.26) if space else 3
        base += BUBBLE_LINE * BUBBLE_INFO_SIZE
    return s, facts


def make_post1(product, real):
    """Post 1: the product photo on the left, the AI's words on the right."""
    tag, head, price, addr = POSTS[0]
    s = Image.new("RGBA", (INNER_W, POST1_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, INNER_W - 1, POST1_H - 1), radius=24, fill=POST_BG + (255,),
                                        outline=POST_EDGE + (255,), width=2)
    s.alpha_composite(post_photo(product, real), (16, 16))
    x0 = 16 + PHOTO_W + 24
    col = INNER_W - x0 - 24
    s.alpha_composite(tag_sprite(tag), (x0, 18))
    y = 80
    y += draw_text_left(s, head, x0, y, 50, WHITE, col, "bold")[1] + 16
    for line in wrap_text(price, 40, "bold", col):
        y += draw_text_left(s, line, x0, y, 40, LIME, col, "bold")[1] + 8
    draw_text_left(s, addr, x0, y + 6, 32, SOFT, col, "semibold")
    return s


def make_post2():
    """Post 2: the headline and the call to action on the left, its price as a badge on the right."""
    tag, head, price, _addr = POSTS[1]
    badge_text, cta_text = price.split("। ", 1)             # "দাম মাত্র ১০০ টাকা।" + "অর্ডার করতে ইনবক্স করুন।"
    badge_text += "।"
    s = Image.new("RGBA", (INNER_W, POST2_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, INNER_W - 1, POST2_H - 1), radius=24, fill=POST_BG + (255,),
                        outline=POST_EDGE + (255,), width=2)
    bw, bh = 250, POST2_H - 36
    bx, by = INNER_W - 18 - bw, 18
    d.rounded_rectangle((bx, by, bx + bw - 1, by + bh - 1), radius=26, fill=LIME + (255,))
    draw_text(s, "দাম মাত্র", bx + bw / 2, by + 24, 30, BG, bw - 30, "bold")
    draw_text(s, badge_text.split(" ", 2)[2], bx + bw / 2, by + 78, 50, BG, bw - 26, "bold")
    x0, col = 30, bx - 30 - 24
    y = 18
    for line in wrap_text(head, 40, "bold", col):
        y += draw_text_left(s, line, x0, y, 40, WHITE, col, "bold")[1] + 6
    cta = pill_sprite(cta_text, 32, BG, CYAN + (255,), None, pad_x=24, pad_y=9)
    tag_s = tag_sprite(tag)
    s.alpha_composite(tag_s, (x0, POST2_H - 16 - cta.height + (cta.height - tag_s.height) // 2))
    s.alpha_composite(cta, (x0 + tag_s.width + 16, POST2_H - 16 - cta.height))
    return s


def make_pin(size=44):
    """A map pin for the shop's address."""
    w, h = int(size * 0.78), size
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    r = w / 2
    d.ellipse((0, 0, w - 1, w - 1), fill=LIME + (255,))
    d.polygon(((w * 0.16, w * 0.72), (w * 0.84, w * 0.72), (w / 2, h - 1)), fill=LIME + (255,))
    d.ellipse((r - w * 0.17, r - w * 0.17, r + w * 0.17, r + w * 0.17), fill=BG + (255,))
    return s


def make_post3():
    """Post 3: the invitation, its price as a tag, and the shop's address in a location row."""
    tag, head, price, addr = POSTS[2]
    s = Image.new("RGBA", (INNER_W, POST3_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, INNER_W - 1, POST3_H - 1), radius=24, fill=POST_BG + (255,),
                        outline=POST_EDGE + (255,), width=2)
    s.alpha_composite(tag_sprite(tag), (30, 14))
    price_tag = pill_sprite(price, 32, LIME, (10, 12, 16, 240), LIME, pad_x=22, pad_y=8)
    s.alpha_composite(price_tag, (INNER_W - 30 - price_tag.width, 14))
    draw_text_left(s, head, 30, 74, 38, WHITE, INNER_W - 60, "bold")
    d.rounded_rectangle((30, 130, INNER_W - 31, 192), radius=18, fill=(12, 30, 44, 255), outline=CYAN + (255,), width=2)
    pin = make_pin(46)
    s.alpha_composite(pin, (48, 130 + (62 - pin.height) // 2))
    draw_text_left(s, addr, 48 + pin.width + 16, 130 + 12, 34, WHITE, INNER_W - 150, "semibold")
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


def post_photo(product, real):
    """The photo of post 1. The example photo carries a strip that says it is an example."""
    if product is None:
        s = Image.new("RGBA", (PHOTO_W, PHOTO_H), (58, 58, 62, 255))
        draw_text(s, "পণ্যের ছবি এখানে বসবে", PHOTO_W / 2, PHOTO_H / 2 - 20, 30, SOFT, PHOTO_W - 20, "semibold")
        return rounded_image(s, 14)
    if real:                                        # the shop's own photo: fill the frame, keep its proportions
        return rounded_image(ImageOps.fit(product, (PHOTO_W, PHOTO_H), Image.LANCZOS).convert("RGBA"), 16)
    w, h = product.size                             # the example photo: the bag, cropped to the frame
    box = (round(0.2631 * w), round(0.2669 * h), round(0.7228 * w), round(0.8464 * h))   # 633 x 445 of 1376 x 768
    photo = Image.new("RGBA", (PHOTO_W, PHOTO_H), (0, 0, 0, 255))
    photo.paste(product.crop(box).resize((PHOTO_W, PHOTO_IMG_H), Image.LANCZOS).convert("RGBA"), (0, 0))
    strip = Image.new("RGBA", (PHOTO_W, PHOTO_LABEL_H), (0, 0, 0, 215))
    draw_text(strip, PHOTO_LABEL, PHOTO_W / 2, 9, text_fit(PHOTO_LABEL, PHOTO_W - 24, 28, "semibold"), WHITE, PHOTO_W - 24, "semibold")
    photo.alpha_composite(strip, (0, PHOTO_IMG_H))
    return rounded_image(photo, 16)


SEND_BTN = make_send_button()
BUBBLE, BUBBLE_FACTS = make_bubble()
_POST_SPRITES = {}


def draw_composer_text(layer, t):
    """The prompt as it is typed into the composer box."""
    x, y = 34, 40
    d = ImageDraw.Draw(layer)
    for i, (line, size, color, weight, t0, t1) in enumerate(COMP_LINES):
        n = int(round(len(line) * clamp01((t - t0) / (t1 - t0))))
        if n:
            w, h = draw_text_left(layer, line[:n], x, y, size, color, INNER_W - 68, weight)
        else:
            w, h = 0, int(size * 1.15)
        typing = t0 <= t < t1                                  # the caret: solid while typing, blinking while it waits
        waiting = t < t0 and (i == 0 or t >= COMP_LINES[i - 1][5])
        if (typing or waiting) and (typing or int(t * 8) % 2 == 0):
            d.rectangle((x + w + 6, y + 2, x + w + 10, y + h - 2), fill=LIME + (255,))
        y += h + (34 if i == 0 else 22)


def status_text(n, t):
    if n == 0:
        return "পোস্ট লিখছে" + "." * (1 + int(t * 5) % 3)
    if n < 3:
        return f"পোস্ট {bn(n)}/৩ তৈরি হয়েছে"
    return "৩টি পোস্ট তৈরি হয়েছে"


def scene_screen(t, shots):
    """“AI দিয়ে দোকানের জন্য তিনটি পোস্ট বিনা খরচে তৈরি করতাম।” - the prompt is typed and sent; it
    stays on screen with the product, the price and the address, and the AI's three posts arrive
    one by one, each in its own layout."""
    product, real = shots
    img = background(t, "plain")
    card = Image.new("RGBA", (CARD_W, CARD_H), CHAT_BG + (255,))
    cd = ImageDraw.Draw(card, "RGBA")

    km = ease_io((t - SEND_T) / MORPH_DUR)                 # the composer becomes the prompt bubble
    ry = COMP_Y + (BUBBLE_Y - COMP_Y) * km
    rh = COMP_H + (BUBBLE_H - COMP_H) * km
    btn_x, btn_y = INNER_X + INNER_W - 76, ry + rh - 76
    if km < 1:
        cd.rounded_rectangle((INNER_X, ry, INNER_X + INNER_W - 1, ry + rh - 1), radius=26,
                             fill=COMPOSER_BG + (255,), outline=LIME + (255,), width=3)
        layer = Image.new("RGBA", (INNER_W, COMP_H), (0, 0, 0, 0))
        draw_composer_text(layer, t)
        comp(card, faded(layer.crop((0, 0, INNER_W, round(rh))), 1 - km), INNER_X, ry)
        comp(card, faded(SEND_BTN, 1 - km), btn_x - SEND_BTN.width // 2, btn_y - SEND_BTN.height // 2)
        if 0.55 < t < SEND_T:                             # the AI is already working on it
            for i in range(3):
                a = 0.35 + 0.65 * abs(math.sin(math.pi * (t * 2.2 - i * 0.22)))
                cd.ellipse((CARD_W / 2 + i * 44 - 11, ry + rh + 90 - 11, CARD_W / 2 + i * 44 + 11, ry + rh + 90 + 11),
                           fill=SOFT + (int(255 * a),))
    if km > 0:
        comp(card, faded(BUBBLE, km), INNER_X, BUBBLE_Y)

    arrived = sum(1 for tp in POST_T if t >= tp)
    for x0, x1, yb, post in BUBBLE_FACTS:                 # the fact a post was built from
        a = smooth((t - POST_T[post] - 0.15) / 0.3)
        if a > 0:
            cd.line((INNER_X + x0, BUBBLE_Y + yb + 9, INNER_X + x0 + (x1 - x0) * a, BUBBLE_Y + yb + 9),
                    fill=CYAN + (255,), width=5)

    sa = smooth((t - SEND_T - MORPH_DUR) / 0.25)
    if sa > 0:                                             # the AI's status line
        cd.ellipse((INNER_X, STATUS_Y, INNER_X + 50, STATUS_Y + 50), outline=LIME + (int(255 * sa),), width=3)
        draw_text(card, "AI", INNER_X + 25, STATUS_Y + 13, 21, LIME, 44, "bold")
        draw_text_left(card, status_text(arrived, t), INNER_X + 66, STATUS_Y + 9, 30, SOFT, 600, "semibold")

    if id(shots) not in _POST_SPRITES:
        _POST_SPRITES[id(shots)] = (make_post1(product, real), make_post2(), make_post3())
    posts = _POST_SPRITES[id(shots)]
    for i, tp in enumerate(POST_T):                        # the three posts arrive one by one
        p = ease_out((t - tp) / 0.34)
        if p <= 0:
            continue
        py = POST_Y[i] + 36 * (1 - p)
        comp(card, faded(posts[i], p), INNER_X, py)
        hot = 1 - smooth((t - tp - 0.45) / 0.4)            # the newest post is outlined for a moment
        if hot > 0:
            cd.rounded_rectangle((INNER_X - 4, py - 4, INNER_X + INNER_W + 3, py + posts[i].height + 3), radius=28,
                                 outline=CYAN + (int(255 * hot * p),), width=5)

    mask = Image.new("L", (CARD_W, CARD_H), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CARD_W - 1, CARD_H - 1), radius=34, fill=255)
    card.putalpha(ImageChops.multiply(card.getchannel("A"), mask))
    img.alpha_composite(card, (CARD_X, CARD_Y))

    tr = (t - SEND_T) / 0.4                                # tap on the send button
    if 0 < tr < 1:
        fx, fd = new_layer()
        cx, cy = CARD_X + btn_x, CARD_Y + btn_y
        r = 46 + 70 * tr
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
        img.alpha_composite(fx)

    ImageDraw.Draw(img).rounded_rectangle((CARD_X, CARD_Y, CARD_X + CARD_W - 1, CARD_Y + CARD_H - 1), radius=34,
                                          outline=CYAN + (255,), width=4)
    img.alpha_composite(SCREEN_CHIP, (CARD_X + CARD_W - SCREEN_CHIP.width - 36, CARD_Y - SCREEN_CHIP.height // 2))
    return img


_SCREEN_LAST = {}


def screen_last_frame(shots):
    """The last frame of the screen scene; the boost scene dissolves out of it."""
    if id(shots) not in _SCREEN_LAST:
        _SCREEN_LAST[id(shots)] = scene_screen(SCENES[2][1] - 1 / FPS, shots)
    return _SCREEN_LAST[id(shots)]


# ----------------------------------------------------------------------------- boost (9.8-17.0 s)
DISSOLVE_T = 0.24                      # the posts of the last scene dissolve into this chart
# Sample numbers, not a real result: how many people wrote to the shop and how many ordered, per post.
# Post 2 shows that many messages do not mean many orders.
RESP = ((10, 5), (8, 1), (3, 0))
INBOX_ALPHA = 175                      # the inbox bars are the lighter series, the orders the bright one
PLOT_L, PLOT_R = 100, 980
BASE_Y = 1160                          # the bars stand on this line
BAR_MAX_H = 600                        # the tallest bar (10 messages)
GROUP_CX = (250, 540, 830)
BAR_W, BAR_GAP = 116, 16
GROW_T = (0.10, 0.34, 0.58)            # step 1: the posts go out one by one, their bars grow from the baseline
GROW_DUR = 0.50
# Line 4 starts VOICE_T into the scene: "যে পোস্টে বেশি অর্ডার আসে" ends at 1.22 s, "এবং প্রাথমিক
# হিসাবেও লাভের সুযোগ থাকে" runs 1.42-3.60 s, "১০০ টাকা শুধু সেটিতেই বুস্ট করতাম" 3.80-5.84 s.
SEL_T = VOICE_T["boost"] + 0.95        # step 2: post 1 is picked, it has the most orders
CALC_T = VOICE_T["boost"] + 1.85       # step 3: the chart leaves, the sample calculation takes its place
TERM_T = tuple(CALC_T + d for d in (0.30, 0.60, 0.90, 1.25))   # ... its four terms, one by one
NOTE_T = VOICE_T["boost"] + 3.85       # the 100 taka is marked as the voice says "১০০ টাকা"
FOOT_T = VOICE_T["boost"] + 4.40       # ... and what this example does not count
STEP_LABELS = ("১ · পোস্ট প্রকাশ ও ফলাফল", "২ · সবচেয়ে বেশি অর্ডার", "৩ · ১০০ টাকা বুস্টের হিসাব")
STEP_T = (0.0, SEL_T, CALC_T)          # only the current step is on screen
STEP_Y = 230
EXAMPLE_TAG = pill_sprite("উদাহরণ · নমুনা সংখ্যা", 28, SOFT, (14, 30, 46, 235), EDGE, pad_y=6, weight="semibold")
# The sample calculation for post 1: the orders it had before any boost, at 100 taka each, 50 taka
# paid for each bag, and the 100 taka that is still to be spent on the boost. It is not a result of
# the boost, and what is left is not called profit: packaging, delivery and other costs are not
# part of this example, and their real amounts are not known. The first number is what the
# confirmed orders would bring in if they all go through (an order can still be cancelled), so it
# is the potential value of the orders, not sales.
_ORDERS = RESP[0][1]
_SALES, _COST, _AD = _ORDERS * 100, _ORDERS * 50, 100
LEDGER_TERMS = ((bn(_SALES), (f"{bn(_ORDERS)}টি অর্ডার", f"× {bn(100)} টাকা"), SOFT),
                (bn(_COST), (f"{bn(_ORDERS)}টি ব্যাগ", f"× {bn(50)} টাকা"), SOFT),
                (bn(_AD), ("বিজ্ঞাপন বাজেট",), CYAN),
                (bn(_SALES - _COST - _AD), ("অবশিষ্ট",), LIME))
LEDGER_SIGNS = ("−", "−", "=")
LEDGER_TITLE = "নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ"
LEDGER_FOOT = ("অর্ডার বাতিল হতে পারে।", "প্যাকেজিং, ডেলিভারি ও অন্যান্য খরচ বাদ — তাই এটি লাভ নয়।")
CALC_X, CALC_Y, CALC_W, CALC_H = 70, 330, 940, 930
CALC_CX = CALC_X + CALC_W / 2
EQ_Y, LABEL_Y, BAR_Y, BAR_H, FOOT_Y = 650, 760, 872, 110, 1076
BAR_W_TOTAL = 840
SEG_W = (BAR_W_TOTAL * _COST // _SALES, BAR_W_TOTAL * _AD // _SALES, BAR_W_TOTAL - BAR_W_TOTAL * (_COST + _AD) // _SALES)
BAR_X0 = CALC_CX - BAR_W_TOTAL / 2
NUM_SIZE, SIGN_SIZE, TERM_GAP = 112, 72, 18



def _layout_equation():
    """The four terms and the three signs in one row; the size shrinks until the row fits."""
    size = NUM_SIZE
    while True:
        nums = [measure(n, size, "bold")[0] for n, _, _ in LEDGER_TERMS]
        sign = measure("−", SIGN_SIZE, "bold")[0]
        total = sum(nums) + 3 * (sign + 2 * TERM_GAP)
        if total <= BAR_W_TOTAL or size <= 60:
            break
        size -= 2
    x = CALC_CX - total / 2
    out = []
    for i, w in enumerate(nums):
        out.append(x + w / 2)
        x += w
        if i < 3:
            out.append(x + TERM_GAP + sign / 2)
            x += sign + 2 * TERM_GAP
    return size, out


EQ_SIZE, EQ_X = _layout_equation()
TERM_SPRITES = [(text_sprite(num, EQ_SIZE, col, "bold", shadow=False)[0],
                 [text_sprite(line, 32, col, "semibold", shadow=False)[0] for line in labels])
                for num, labels, col in LEDGER_TERMS]
SIGN_SPRITES = [text_sprite(s, SIGN_SIZE, MUTED, "bold", shadow=False)[0] for s in LEDGER_SIGNS]
GROUP_LABELS = [text_sprite(f"পোস্ট {bn(i + 1)}", 46, WHITE, "bold", shadow=False)[0] for i in range(3)]
GROUP_LABELS_SOFT = [text_sprite(f"পোস্ট {bn(i + 1)}", 46, SOFT, "bold", shadow=False)[0] for i in range(3)]
FOOT_SIZE = text_fit(LEDGER_FOOT[1], 780, 32, "semibold")
FOOT_SPRITES = [text_sprite(line, FOOT_SIZE, SOFT, "semibold", shadow=False)[0] for line in LEDGER_FOOT]


def make_selected_label():
    """“✓ পোস্ট ১” in lime: the post that is picked."""
    mask, (left, top, right, bottom) = ink_text("পোস্ট ১", 46, "bold")
    r = 26
    w, h = 2 * r + 12 + right - left, max(2 * r, bottom - top)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    cx, cy = r, h / 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
    d.line([(cx - 12, cy + 1), (cx - 4, cy + 10), (cx + 13, cy - 9)], fill=BG + (255,), width=7, joint="curve")
    s.paste(Image.new("RGBA", mask.size, LIME + (255,)), (2 * r + 12 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


def make_step_chip(label, with_note=False):
    """The chip that names the current step; the third one carries the 100-taka card."""
    mask, (left, top, right, bottom) = ink_text(label, 36, "bold")
    h = 72
    icon_w = (note_sprite(32).width + 12) if with_note else 0
    w = right - left + icon_w + 56
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=LIME + (255,))
    x = 28
    if with_note:
        n = note_sprite(32)
        s.alpha_composite(n, (x, (h - n.height) // 2))
        x += n.width + 12
    s.paste(Image.new("RGBA", mask.size, BG + (255,)), (x - left, (h - (bottom - top)) // 2 - top), mask)
    return s


def make_legend():
    """The two series of the chart, top right of the plot."""
    items = (("ইনবক্স", CYAN, INBOX_ALPHA), ("নিশ্চিত অর্ডার", LIME, 255))
    boxes = [ink_text(t, 30, "semibold") for t, _, _ in items]
    w = sum(34 + 10 + (r - l) for _, (l, _, r, _) in boxes) + 30
    h = max(b - t for _, (_, t, _, b) in boxes) + 8
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    x = 0
    for (m, (l, t, r, b)), (text, col, a) in zip(boxes, items):
        d.rounded_rectangle((x, (h - 30) // 2, x + 33, (h + 30) // 2), radius=6, fill=col + (a,))
        s.paste(Image.new("RGBA", m.size, SOFT + (255,)), (x + 44 - l, (h - (b - t)) // 2 - t), m)
        x += 34 + 10 + (r - l) + 30
    return s


def make_info_icon(size=44):
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.ellipse((1, 1, size - 2, size - 2), outline=SOFT + (255,), width=3)
    d.ellipse((size / 2 - 3, size * 0.24, size / 2 + 3, size * 0.30), fill=SOFT + (255,))
    d.line((size / 2, size * 0.42, size / 2, size * 0.72), fill=SOFT + (255,), width=5)
    return s


STEP_CHIPS = [make_step_chip(label, with_note=(i == 2)) for i, label in enumerate(STEP_LABELS)]
SELECTED_LABEL = make_selected_label()
TITLE_SPRITE = text_sprite(LEDGER_TITLE, text_fit(LEDGER_TITLE, CALC_W - 112 - SELECTED_LABEL.width, 38, "bold"),
                           CYAN, "bold", shadow=False)[0]
LEGEND = make_legend()
INFO_ICON = make_info_icon()


def chart_layer(t):
    """The three posts with their results: two bars each, the numbers and the post's name."""
    layer, d = new_layer()
    sel = smooth((t - SEL_T) / 0.3)                      # step 2: post 1 is picked
    d.line((PLOT_L, BASE_Y, PLOT_R, BASE_Y), fill=(70, 96, 118, 255), width=3)          # the axis
    for val in (5, 10):                                                                   # two grid lines
        y = BASE_Y - BAR_MAX_H * val / 10
        d.line((PLOT_L, y, PLOT_R, y), fill=(28, 46, 64, 255), width=2)
    for i in range(3):
        grow = ease_out((t - GROW_T[i]) / GROW_DUR)
        if grow <= 0:
            continue
        cx = GROUP_CX[i]
        inbox, orders = RESP[i]
        picked = i == 0 and sel > 0
        orders_col = LIME if i == 0 else mix(LIME, DIM_LIME, sel)       # the others calm down, they stay readable
        num_col = mix(WHITE, LIME, sel) if i == 0 else WHITE
        series = ((cx - BAR_GAP / 2 - BAR_W, inbox, CYAN, INBOX_ALPHA, 46, "semibold", CYAN),
                  (cx + BAR_GAP / 2, orders, orders_col, 255, 72, "bold", num_col))
        for x, val, col, a, size, weight, num_col in series:
            h = BAR_MAX_H * val / 10 * grow
            if h >= 2:
                d.rounded_rectangle((x, BASE_Y - h, x + BAR_W - 1, BASE_Y - 1), radius=min(12, h / 2), fill=col + (a,))
            num = text_sprite(bn(val), size, num_col if val else SOFT, weight, shadow=False)[0]
            put(layer, num, x + BAR_W / 2, BASE_Y - h - 8 - num.height / 2, clamp01(grow * 1.6))
        ly = BASE_Y + 20 + GROUP_LABELS[i].height / 2
        if i == 0:                                         # "পোস্ট ১" becomes "✓ পোস্ট ১" in lime
            put(layer, GROUP_LABELS[0], cx, ly, 1 - sel)
            put(layer, SELECTED_LABEL, cx, BASE_Y + 20 + SELECTED_LABEL.height / 2, sel)
        else:                                              # the other two stay, at medium brightness
            put(layer, GROUP_LABELS[i], cx, ly, 1 - sel)
            put(layer, GROUP_LABELS_SOFT[i], cx, ly, sel)
    put(layer, LEGEND, PLOT_R - LEGEND.width / 2, 330, smooth((t - 0.3) / 0.3))
    if sel > 0:                                          # the lime frame and the check mark
        x0, x1 = GROUP_CX[0] - 158, GROUP_CX[0] + 158
        y0, y1 = BASE_Y - BAR_MAX_H - 76, BASE_Y + 20 + GROUP_LABELS[0].height + 22
        d.rounded_rectangle((x0, y0, x1, y1), radius=30, outline=LIME + (int(255 * sel),), width=6)
        r = 34 * min(pop((t - SEL_T - 0.15) / 0.3), 1.1)
        if r > 2:
            cx, cy = x1 - 6, y0 + 6
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
            d.line([(cx - 15 * r / 34, cy + 1 * r / 34), (cx - 4 * r / 34, cy + 12 * r / 34), (cx + 16 * r / 34, cy - 11 * r / 34)],
                   fill=BG + (255,), width=max(3, int(8 * r / 34)), joint="curve")
    return layer


def calc_layer(t):
    """The sample calculation for the picked post: each amount is taken off in turn."""
    layer, d = new_layer()
    d.rounded_rectangle((CALC_X, CALC_Y, CALC_X + CALC_W - 1, CALC_Y + CALC_H - 1), radius=34,
                        fill=PANEL + (255,), outline=EDGE + (255,), width=3)
    put(layer, SELECTED_LABEL, CALC_X + 44 + SELECTED_LABEL.width / 2, CALC_Y + 76)   # the same post as in the chart
    put(layer, TITLE_SPRITE, CALC_X + 44 + SELECTED_LABEL.width + 24 + TITLE_SPRITE.width / 2, CALC_Y + 76)
    for i, (num, label) in enumerate(TERM_SPRITES):
        if t <= TERM_T[i]:
            continue
        ta = smooth((t - TERM_T[i]) / 0.25)
        cx = EQ_X[2 * i]
        s = 1 + (0.12 * math.sin(math.pi * clamp01((t - TERM_T[i]) / 0.3)) if i == 3 else 0.0)
        put(layer, scaled(num, s), cx, EQ_Y + 16 * (1 - ta), ta)
        for k, line in enumerate(label):
            put(layer, line, cx, LABEL_Y + 44 * k + 12 * (1 - ta), ta)
        if i:                                           # the sign in front of this term
            put(layer, SIGN_SPRITES[i - 1], EQ_X[2 * i - 1], EQ_Y + 16 * (1 - ta), ta)

    g1 = smooth((t - TERM_T[1]) / 0.3)                  # 250 taken off ...
    g2 = smooth((t - TERM_T[2]) / 0.3)                  # ... 100 taken off ...
    g3 = smooth((t - TERM_T[3]) / 0.3)                  # ... 150 left
    if t > TERM_T[0]:
        ba = smooth((t - TERM_T[0]) / 0.25)
        live = BAR_W_TOTAL - SEG_W[0] * g1 - SEG_W[1] * g2
        # what was taken off: (x, width, grow, the part that stays visible from .. to, amount)
        ghosts = ((BAR_X0, SEG_W[0], g1, BAR_X0 + live, BAR_X0 + SEG_W[0], _COST),
                  (BAR_X0 + SEG_W[0], SEG_W[1], g2, BAR_X0 + SEG_W[0], BAR_X0 + SEG_W[0] + SEG_W[1], _AD))
        for x, w, g, _v0, _v1, _amount in ghosts:
            if g > 0:
                gy = BAR_Y + 22 * g
                d.rounded_rectangle((x + 3, gy + 3, x + w - 4, gy + BAR_H - 4), radius=18,
                                    fill=(12, 24, 40, int(255 * g)), outline=EDGE + (int(255 * g),), width=2)
        col = mix(WHITE, LIME, g3)
        d.rounded_rectangle((BAR_X0, BAR_Y, BAR_X0 + live - 1, BAR_Y + BAR_H - 1), radius=18, fill=col + (int(255 * ba),))
        left = _SALES if g1 < 0.5 else (_SALES - _COST if g2 < 0.5 else _SALES - _COST - _AD)   # what is left
        lab = text_sprite(bn(left), 44, BG, "bold", shadow=False)[0]
        put(layer, lab, BAR_X0 + live / 2, BAR_Y + BAR_H / 2, ba)
        for _x, _w, g, v0, v1, amount in ghosts:           # the amounts that were taken off, beside what is left
            if g > 0:
                put(layer, text_sprite(f"−{bn(amount)}", 36, MUTED, "bold", shadow=False)[0],
                    (v0 + v1) / 2, BAR_Y + 22 * g + BAR_H / 2, g)

    na = smooth((t - NOTE_T) / 0.3)                     # the 100 taka: the whole ad budget
    if na > 0:
        x = EQ_X[4]
        d.line((x - 96, EQ_Y + 74, x - 96 + 192 * na, EQ_Y + 74), fill=CYAN + (255,), width=6)
        put(layer, scaled(note_sprite(38), 0.8 + 0.2 * pop(clamp01((t - NOTE_T) / 0.3))), x, EQ_Y - 132 - 30 * (1 - na), na)
    fa = smooth((t - FOOT_T) / 0.3)                     # the costs that this example does not count
    if fa > 0:
        y = FOOT_Y + 10 * (1 - fa)
        put(layer, INFO_ICON, CALC_X + 50 + INFO_ICON.width / 2, y + 38, fa)
        for k, sprite in enumerate(FOOT_SPRITES):
            put(layer, sprite, CALC_X + 50 + 64 + sprite.width / 2, y + 18 + k * 54 + sprite.height / 2, fa)
    return layer


def scene_boost(t, shots):
    """“যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেটিতেই বুস্ট করতাম।”
    - step 1: the three posts with their results (sample numbers); step 2: the one with the most
    orders is picked; step 3: the chart leaves and a sample calculation shows what is left before
    the costs that are not counted, with the 100 taka as the ad budget."""
    img = background(t, "plain")
    cur = max(i for i in range(3) if t >= STEP_T[i])          # the chip names the current step
    a = smooth((t - STEP_T[cur]) / 0.22)
    chip = STEP_CHIPS[cur]
    put(img, chip, 70 + chip.width / 2, STEP_Y + 10 * (1 - a), a)
    if cur > 0 and a < 1:
        prev = STEP_CHIPS[cur - 1]
        put(img, prev, 70 + prev.width / 2, STEP_Y, 1 - a)
    put(img, EXAMPLE_TAG, 1010 - EXAMPLE_TAG.width / 2, STEP_Y, smooth(t / 0.3))

    ca = 1 - smooth((t - CALC_T) / 0.28)                      # the chart leaves as the calculation comes
    if ca > 0:
        img.alpha_composite(faded(chart_layer(t), ca), (0, -round(50 * (1 - ca))))
    ka = smooth((t - CALC_T - 0.08) / 0.32)
    if ka > 0:
        img.alpha_composite(faded(calc_layer(t), ka), (0, round(50 * (1 - ka))))

    k = smooth(t / DISSOLVE_T)                                # ... out of the last frame of the screen scene
    if k < 1 and shots is not None:
        put(img, screen_last_frame(shots), W / 2, H / 2, 1 - k)
    return img


# ----------------------------------------------------------------------------- ask (17.0-22.4 s)
ASK_L0 = text_sprite("ডিজিটাল মার্কেটিংয়ের জন্য", 66, SOFT, "semibold")[0]     # what the 100 taka is for
ASK_SIZE = 100
_a, _ap = text_sprite("১০০ টাকা", ASK_SIZE, LIME, "bold")
_b, _bp = text_sprite("পেলে তুমি", ASK_SIZE, WHITE, "bold")
ASK_L1 = Image.new("RGBA", (_a.width + _b.width + 22, max(_a.height, _b.height)), (0, 0, 0, 0))
ASK_L1.alpha_composite(_a, (0, (_b.height - _a.height) // 2))
ASK_L1.alpha_composite(_b, (_a.width + 22, (_a.height - _b.height) // 2))
ASK_Q, _ASK_Q_PAD = text_sprite("কী করতে", 210, LIME, "bold")
ASK_QY = 995                         # centre line of the big question
ASK_MARK_SIZE = 220
ASK_MARK, _ASK_MARK_PAD = text_sprite("?", ASK_MARK_SIZE, LIME, "bold")
_ASK_BASELINE = sprite_baseline("কী করতে", 210, _ASK_Q_PAD)
_ASK_MARK_BASELINE = sprite_baseline("?", ASK_MARK_SIZE, _ASK_MARK_PAD)
ASK_MARK_CY = ASK_QY - ASK_Q.height / 2 + _ASK_BASELINE - (_ASK_MARK_BASELINE - ASK_MARK.height / 2)
_aq_mask = shaped_mask("কী করতে", 210, "bold")
_aq0, _aq1 = ink_box(_aq_mask)[0], ink_box(_aq_mask)[2]
_am_mask = shaped_mask("?", ASK_MARK_SIZE, "bold")
_am0, _am1 = ink_box(_am_mask)[0], ink_box(_am_mask)[2]
ASK_INK_W = (_aq1 - _aq0) + MARK_GAP + (_am1 - _am0)
ASK_QX = W / 2 - ASK_INK_W / 2 - _aq0             # left edge of the mask of "কী করতে"
ASK_MARK_CX = mark_cx(ASK_QX + _aq1, ASK_MARK, _ASK_MARK_PAD, _am_mask, MARK_GAP)
ASK_L0_Y, ASK_L1_Y, ASK_CTA_Y = 630, 775, 1285
# The voice (line 5, 4.38 s) says "ডিজিটাল মার্কেটিংয়ের জন্য" 0.08-1.57 s, "১০০ টাকা পেলে তুমি"
# 1.72-2.84 s, "কী করতে?" 2.95-3.45 s and "কমেন্টে বলো" 3.92-4.46 s. The whole question and the
# button arrive together; each part swells when it is spoken.
ASK_PULSE = tuple(VOICE_T["ask"] + d for d in (0.08, 1.72, 2.95, 3.92))
ASK_IN_T = (0.00, 0.06, 0.12)        # the three lines of the question ...
ASK_CTA_T = 0.20                     # ... and the button, all within the first half second


def make_cta():
    """The one call to action: a lime pill with a comment bubble."""
    mask, (left, top, right, bottom) = ink_text("কমেন্টে বলো", 64, "bold")
    h = bottom - top + 40
    icon_w = 76
    w = right - left + icon_w + 18 + 84
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=LIME + (255,))
    x0, y0, x1, y1 = 40, (h - 56) // 2, 40 + icon_w, (h + 56) // 2 - 8       # the bubble
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=BG + (255,))
    d.polygon(((x0 + 14, y1 - 3), (x0 + 38, y1 - 3), (x0 + 12, y1 + 16)), fill=BG + (255,))
    for k in (-1, 0, 1):
        d.ellipse((x0 + icon_w / 2 + k * 17 - 5, (y0 + y1) / 2 - 5, x0 + icon_w / 2 + k * 17 + 5, (y0 + y1) / 2 + 5),
                  fill=LIME + (255,))
    s.paste(Image.new("RGBA", mask.size, BG + (255,)), (40 + icon_w + 18 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


ASK_CTA = make_cta()


def scene_ask(t):
    """“ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা পেলে তুমি কী করতে? কমেন্টে বলো।” - the whole question and the
    comment button appear together and stay to the end."""
    img = background(t, "glow")
    for i, (sprite, cx, cy) in enumerate(((ASK_L0, W / 2, ASK_L0_Y), (ASK_L1, W / 2, ASK_L1_Y),
                                          (ASK_Q, ASK_QX + _aq_mask.width / 2, ASK_QY))):
        a = smooth((t - ASK_IN_T[i]) / 0.30)
        put(img, scaled(sprite, 1 + bump(t, ASK_PULSE[i], amp=0.06)), cx, cy + 30 * (1 - a), a)
    a = smooth((t - ASK_IN_T[2]) / 0.30)
    if a > 0:
        put(img, rotated(ASK_MARK, 3 * math.sin(math.tau * t / 1.3)), ASK_MARK_CX, ASK_MARK_CY + 30 * (1 - a), a)
    k = clamp01((t - ASK_CTA_T) / 0.32)
    if k > 0:
        pulse = 1 + bump(t, ASK_PULSE[3], dur=0.45, amp=0.08)
        if t > ASK_PULSE[3] + 0.45:
            pulse = 1 + 0.03 * math.sin(math.tau * (t - ASK_PULSE[3] - 0.45) / 0.9)
        put(img, scaled(ASK_CTA, (0.7 + 0.3 * pop(k)) * pulse), W / 2, ASK_CTA_Y + 24 * (1 - smooth(k)), clamp01(k * 3))
    return img


# ----------------------------------------------------------------------------- assembly
def draw_caption(img, text, cy=CAPTION_CY):
    """The voice line under the scene: white text with a soft shadow, no box."""
    mask, (left, top, right, bottom) = ink_text(text, CAPTION_SIZE, "semibold")
    x, y = (W - (right - left)) // 2 - left, cy - (bottom - top) // 2 - top
    glow = mask.filter(ImageFilter.GaussianBlur(8))
    img.paste(Image.new("RGBA", mask.size, (2, 6, 12, 215)), (x + 2, y + 5), glow)
    img.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (x, y), mask)
    return img


def frames(mode):
    shots = load_screen() if mode == "draft" else None
    captions = {"spend": CAP_SPEND, "screen": CAP_SCREEN, "boost": CAP_BOOST}
    if mode == "hook":
        plan = [("hook", SCENES[0][1])]
    elif mode == "2d":
        plan = [(name, dur) for name, dur in SCENES if name != "screen"]
    else:
        plan = list(SCENES)
    for name, dur in plan:
        cap = captions.get(name) if mode == "draft" else None
        for i in range(round(FPS * dur)):
            t = i / FPS
            if name == "hook":
                img = scene_hook(t)
            elif name == "spend":
                img = scene_spend(t)
            elif name == "boost":
                img = scene_boost(t, shots)
            elif name == "ask":
                img = scene_ask(t)
            else:
                img = scene_screen(t, shots)
            if cap:
                text = cap
                if isinstance(cap, tuple):           # more than one caption: the last one that has started
                    text = [txt for t0, txt in cap if t >= t0][-1]
                img = draw_caption(img, text, CAPTION_CY_SCREEN if name == "screen" else CAPTION_CY)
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
    p.add_argument("--only-hook", action="store_true", help="Render only the 3.1 s hook.")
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

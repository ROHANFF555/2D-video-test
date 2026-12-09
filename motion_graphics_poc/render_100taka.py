#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: hook, spend, AI-chat screen, results and closing question.

Timeline (22.6 s, see timeline.py): hook 3.1 s | spend 2.3 s | screen 4.4 s | boost 7.2 s | ask 5.6 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the 2D scenes only, no captions, no chat scene
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 3.1 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264 at 8 Mbps (YouTube's recommended upload bitrate for 1080p30),
no audio; the voice is mixed by mix_100taka_tts.py.

What the viewer sees (seventeenth pass, sixteenth review):

* Three colours on dark navy throughout: lime for what matters, cyan for the second voice, white
  for text. No other accent colour is used, and a border is drawn only where it carries meaning.
* Hook: the first line enters with a slight glitch (0.3 s) and is plain after that. The 100-taka
  card then becomes the headline in one motion: it turns to face the viewer while its tilt
  straightens, its outline widens around "১০০ টাকা?" and its number grows into the headline's
  "১০০". Then the question, and the three options one after the other.
* Spend: the boost button is crossed out, the wallet opens, the card shrinks as it goes down to
  the wallet's mouth and slips inside, and the wallet closes.
* Screen: the chat panel is on screen from the first frame, with the prompt being typed in its
  composer at the bottom (the voice starts 0.05 s into the scene, and the panel must not come
  later than the words). The panel is a quiet navy card and the prompt a plain dark card: neither
  is outlined. The prompt is set at 56 px, so that the product, the price, the shop and the
  address can be read on a phone; it is sent, flies up into the panel and stays there. A row
  under it lists what every post contains and counts the posts made so far; that row is the
  video's own note, not a line of the prompt. Post 1 then arrives in detail - the product photo,
  the headline, the price and the shop's address - and posts 2 and 3 follow as two brief
  previews, two lines each: the post's number and its headline, then its price and the shop's
  address, so that every post is seen to carry the product, the price and the address.
* Boost: first the three posts go out one by one and their results rise as bars, then post 1 is
  picked (a quiet lime frame and a check mark; the three posts look alike), then the chart leaves
  and a sample calculation takes its place: its card starts with the title and grows by one row
  every time a number arrives. The voice line rides on the card's lower edge while the card
  grows, so the space between them is never empty. The legend and the sample tag are set at 40
  and 38 px. The card is a little larger and the whole group sits a little lower, so that it is
  centred in the safe area.
* Ask: the question appears in three steps with the voice - what the money is for, the question
  itself (a small pop), then the comment button - and the picture holds for 1.1 s after the voice
  has finished.

The text is one family in two weights (type_bn.py): Hind Siliguri SemiBold for the large display
text and for running text, Bold for numbers, chips and the headlines of the posts. The prompt and the three posts are the user's own AI-chat text
(assets/screen/chat_prompt.png is the screenshot), re-typeset so that it can be read on a phone;
the square brackets around the product, the price and the shop are left out, as before. Two
things in that text differ from the screenshots: the shop's name is written "Rohan Bag House" in
the prompt as well, the spelling the posts use (the screenshot has "Rohan bag house"; the
fourteenth review asked for one spelling), and post 2 has one sentence that is not in the AI's
answer ("অর্ডার করতে ইনবক্স করুন।"); the reviewer asked for it and the user approved it on
2026-12-07.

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
from timeline import SCENES, VOICE_START  # noqa: E402
from render_short import BG, CYAN, LIME, MUTED, PANEL, WHITE, pop, smooth  # noqa: E402
from type_bn import (baseline_in_mask, draw_text, draw_text_left, ease_out, ink_box, ink_text, measure,  # noqa: E402
                     pill_sprite, shaped_mask, sprite_baseline, text_fit, text_sprite)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
SOFT = (214, 224, 234)                 # white at medium brightness, for text that is not the point
EDGE = (46, 77, 91)                    # hairlines and quiet outlines
CAPTION_SIZE, CAPTION_CY = 46, 1345    # the voice line sits under the scene, inside the safe area
CAPTION_CY_SPEND = 1335                # the wallet is short: its caption sits closer to it
CAPTION_CY_SCREEN = 1445               # the chat panel is as tall as the safe area allows (the previews are two lines now)
CAPTION_CY_SCENE = {"spend": CAPTION_CY_SPEND, "screen": CAPTION_CY_SCREEN}
# YouTube Shorts covers the top ~10% and the bottom ~20% of the frame with its own interface, so
# everything that matters stays between y = 190 and y = 1500.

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
             (VOICE_T["boost"] + 3.70, "১০০ টাকা শুধু সেই পোস্টেই\nBoost করতাম।"))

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


def squashed(sprite, f):
    """The sprite while the card is still turning to face the viewer: f of its full width."""
    if f > 0.999:
        return sprite
    return sprite.resize((max(1, round(sprite.width * f)), sprite.height), Image.LANCZOS)


def glitched(sprite, t, t0=0.0, dur=0.30):
    """The text as it enters: for `dur` seconds its four horizontal bands are shifted sideways by a
    few pixels (a slight glitch), then it is the plain text."""
    if t >= t0 + dur:
        return sprite
    e = clamp01((t - t0) / dur)
    amp = 10 * (1 - e) ** 1.5
    signs = ((1.0, -0.8, 0.5, -0.6), (-0.9, 0.7, -0.5, 0.8))[int((t - t0) * 15) % 2]
    cuts = (0, round(sprite.height * 0.26), round(sprite.height * 0.52), round(sprite.height * 0.78), sprite.height)
    out = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    for i in range(4):
        comp(out, sprite.crop((0, cuts[i], sprite.width, cuts[i + 1])), round(signs[i] * amp), cuts[i])
    return out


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


def dashed(d, p0, p1, fill, width=3, dash=14, gap=10):
    """A dashed straight line (Pillow has no dash pattern)."""
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        d.line((x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end), fill=fill, width=width)
        pos += dash + gap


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
L1_Y, BIG_Y, Q_Y, CHIPS_Y = 600, 860, 1130, 1392
BIG_SIZE, MARK_SIZE = 216, 204
HOOK_L1, _ = text_sprite("ডিজিটাল মার্কেটিংয়ে", 104, CYAN, "semibold")
HOOK_BIG, _BIG_PAD = text_sprite("১০০ টাকা", BIG_SIZE, LIME, "bold")      # Bold: its "১" has the flag and the stem
HOOK_MARK, _HOOK_MARK_PAD = text_sprite("?", MARK_SIZE, LIME, "bold")
_big_mask = shaped_mask("১০০ টাকা", BIG_SIZE, "bold")
_b0, _btop, _b1, _bbot = ink_box(_big_mask)
_w100 = measure("১০০", BIG_SIZE, "bold")[0]                       # the "১০০" is the left part of the headline
_after = np.where(np.asarray(_big_mask)[:, _b0 + _w100:].max(axis=0) > 0)[0]
_split = _b0 + _w100 + int(_after[0]) // 2                     # a column in the gap between the two words
HOOK_BIG_TAKA = HOOK_BIG.crop((_split + _BIG_PAD, 0, HOOK_BIG.width, HOOK_BIG.height))
BIG_TOTAL = (_b1 - _b0) + MARK_GAP + measure("?", MARK_SIZE, "bold")[0]      # centred by what is drawn
BIG_X0 = (W - BIG_TOTAL) / 2                                  # left edge of the ink of "১০০ টাকা"
BIG_TAKA_CX = BIG_X0 - _b0 + _split + HOOK_BIG_TAKA.width / 2
BIG_MARK_CX = mark_cx(BIG_X0 + (_b1 - _b0), HOOK_MARK, _HOOK_MARK_PAD, shaped_mask("?", MARK_SIZE, "bold"), MARK_GAP)
BIG_BASELINE = sprite_baseline("১০০ টাকা", BIG_SIZE, _BIG_PAD, "bold")               # row of the baseline inside HOOK_BIG
_MARK_BASELINE = sprite_baseline("?", MARK_SIZE, _HOOK_MARK_PAD, "bold")
BIG_MARK_CY = BIG_Y - HOOK_BIG.height / 2 + BIG_BASELINE - (_MARK_BASELINE - HOOK_MARK.height / 2)
# Where the centre of the "১০০" of the headline is: the card's number ends up exactly there.
_cols100 = np.where(np.asarray(_big_mask)[:, _b0:_b0 + _w100].max(axis=0) > 0)[0]
_rows = np.where(np.asarray(_big_mask)[:, _b0:_b0 + _w100].max(axis=1) > 0)[0]
X100 = BIG_X0 + (int(_cols100[0]) + int(_cols100[-1]) + 1) / 2
Y100 = BIG_Y - HOOK_BIG.height / 2 + (int(_rows[0]) + int(_rows[-1]) + 1) / 2 - _btop + _BIG_PAD
BIG_INK_H = HOOK_BIG.height - 2 * _BIG_PAD
# The outline of the card widens into this frame around the whole headline, then fades away.
HEAD_RECT = (BIG_X0 - 24, BIG_Y - BIG_INK_H / 2 - 26, BIG_X0 + BIG_TOTAL + 24, BIG_Y + BIG_INK_H / 2 + 26)

Q_SIZE, Q_CX, Q_GAP = 132, 510, 32
Q_WORDS = ("তুমি", "কী", "করবে")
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
           + sum((_q_masks[i].width - _q_b[i][2]) + Q_GAP + _q_b[i + 1][0] for i in range(2))
           + MARK_GAP + (_qm1 - _qm0))
Q_X0 = Q_CX - Q_INK_W / 2                            # left edge of the ink of "তুমি"
Q_MASK_X0 = Q_X0 - _q_b[0][0]                        # left edge of the first word's mask
Q_WORD_CX = [Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:i]) + _q_masks[i].width / 2 for i in range(3)]
_q_last_left = Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:2])
Q_MARK_CX = mark_cx(_q_last_left + _q_b[2][2], Q_MARK, _Q_MARK_PAD, _qm_mask, MARK_GAP)
_Q_MARK_BASELINE = sprite_baseline("?", Q_MARK_SIZE, _Q_MARK_PAD, "semibold")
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
SPIN_T = 0.55                       # the card has turned to face the viewer by now
CARD_NUM = 150                      # the number on the card at rest (the card is 2.03x the base drawing)
MERGE_T, MERGE_DUR = 0.30, 1.15     # one motion: the tilted card turns to face the viewer and becomes the headline
Q_T = (1.85, 1.95, 2.05, 2.15)      # তুমি, কী, করবে, ?
CHIP_T = (2.16, 2.36, 2.56)      # one after the other


def hook_card(t):
    """(cx, cy, number size, tilt, flip, merge, frame cy) of the 100-taka card. The card turns to
    face the viewer and becomes the headline in one motion: its tilt is still straightening while
    its outline widens and its number grows (fourteenth review: tilt and headline were two
    separate movements)."""
    u = clamp01(t / SPIN_T)
    e = 1 - (1 - u) ** 3
    flip = math.cos(math.radians(52) * (1 - e))          # the card turns to face the viewer ...
    k = ease_io((t - MERGE_T) / MERGE_DUR)               # ... and becomes the headline
    tilt = -17 * (1 - k)
    fy = BIG_Y + 26 * (1 - e)                            # where the card's frame is before it starts to move
    num = CARD_NUM + (BIG_SIZE - CARD_NUM) * k
    cx = W / 2 + (X100 - W / 2) * k
    cy = fy + (Y100 - fy) * k
    return cx, cy, int(round(num)), tilt, flip, k, fy


def scene_hook(t):
    """“ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? তুমি কী করবে?” - the card turns in and becomes the headline in one
    motion; then the question and the three options."""
    img = background(t, "dots")
    # A slight glitch, then plain. The line starts at 80 % opacity, not 35 %: the first frame is
    # also the cover of the Short, and it used to be dim there (review of the twentieth pass).
    put(img, glitched(HOOK_L1, t), W / 2, L1_Y, 0.80 + 0.20 * clamp01(t / 0.08))

    cx, cy, num, tilt, flip, k, fy = hook_card(t)
    s = num / NOTE_BASE
    fa = 1 - smooth((k - 0.72) / 0.28)                    # the outline fades once the headline is whole
    if fa > 0:                                            # the card's frame, widening into the frame of the headline
        w, h = int(300 * s), int(150 * s)
        box = (lerp(W / 2 - w / 2 + 2, HEAD_RECT[0], k), lerp(fy - h / 2 + 2, HEAD_RECT[1], k),
               lerp(W / 2 + w / 2 - 3, HEAD_RECT[2], k), lerp(fy + h / 2 - 3, HEAD_RECT[3], k))
        pad = 10                                          # room for the tilt
        frame = Image.new("RGBA", (round(box[2] - box[0]) + pad * 2, round(box[3] - box[1]) + pad * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(frame)
        radius = lerp(22 * s, 34, k)
        d.rounded_rectangle((pad, pad, frame.width - 1 - pad, frame.height - 1 - pad), radius=radius,
                            fill=(22, 44, 58, int(255 * (1 - k) * fa)), outline=LIME + (int(255 * fa),),
                            width=round(lerp(max(3, 6 * s), 6, k)))
        inset = lerp(16 * s, 30, k)
        d.rounded_rectangle((pad + inset, pad + inset, frame.width - 1 - pad - inset, frame.height - 1 - pad - inset),
                            radius=max(4, radius - inset * 0.6),
                            outline=LIME + (int(64 * (1 - k) * fa),), width=max(1, round(2 * s * (1 - k) + 1)))
        put(img, squashed(rotated(frame, tilt), flip), (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    put(img, squashed(rotated(note_number(num), tilt), flip), cx, cy)
    if k > 0:
        a = smooth((k - 0.35) / 0.45)                     # "টাকা?" joins the number that has just arrived
        if a > 0:
            put(img, HOOK_BIG_TAKA, BIG_TAKA_CX - 36 * (1 - a), BIG_Y, a)
            put(img, rotated(HOOK_MARK, 2 * math.sin(math.tau * t / 1.3)), BIG_MARK_CX - 36 * (1 - a), BIG_MARK_CY, a)

    for i, sprite in enumerate(_q_sprites):              # the question, word by word
        a = clamp01((t - Q_T[i]) / 0.12)
        if a > 0:
            put(img, scaled(sprite, 0.7 + 0.3 * pop(clamp01((t - Q_T[i]) / 0.26))), Q_WORD_CX[i], Q_Y + _q_h / 2, a)
    a = clamp01((t - Q_T[3]) / 0.12)
    if a > 0:
        put(img, scaled(rotated(Q_MARK, 3 * math.sin(math.tau * t / 1.1 + 1.0)), 0.7 + 0.3 * pop(clamp01((t - Q_T[3]) / 0.26))),
            Q_MARK_CX, Q_MARK_CY, a)
    for i, chip in enumerate(HOOK_CHIPS):
        k = pop(clamp01((t - CHIP_T[i]) / 0.26))
        if k > 0:
            put(img, scaled(chip, k), HOOK_CHIP_X[i], CHIPS_Y + 5 * math.sin(math.tau * t / 1.4 - i * 0.9))
    return img


# ----------------------------------------------------------------------------- spend (3.1-5.4 s)
BTN_Y = 360
NOTE_SIZE, NOTE_IN_SIZE = 120, 62                 # the card: 1.62x the base drawing, 0.84x once it is in the wallet
NOTE_Y0, NOTE_Y1 = 620, 1085                     # ... from above the wallet to inside it
WAL_X0, WAL_X1, WAL_TOP, WAL_BOT = 262, 818, 930, 1260
WAL_CX = (WAL_X0 + WAL_X1) / 2
HINGE_Y = 912                                    # the flap is attached here
FLAP_DROP = 150                                  # how far the flap reaches below the hinge when closed
SP_CROSS_T, SP_CROSS_DUR = 0.15, 0.30            # the voice: "আমি হলে" 0.0-0.6 s, "এখনই খরচ করতাম না" 0.6-2.1 s
SP_OPEN_T, SP_OPEN_DUR = 0.36, 0.26              # the wallet opens ...
SP_DROP_T, SP_DROP_HOLD, SP_DROP_END = 0.56, 0.98, 1.30              # ... the note goes in ...
SP_CLOSE_T, SP_CLOSE_DUR = 1.32, 0.26            # ... and the wallet closes
SP_SAVED_T = 1.62
WALLET_FILL, WALLET_EDGE = (27, 52, 78), (92, 124, 148)
FLAP_FILL, FLAP_INSIDE = (38, 70, 100), (20, 40, 60)


def make_boost(label="বুস্ট", size=66, fill=LIME, fg=BG):
    mask, (left, top, right, bottom) = ink_text(label, size, "bold")
    px, py = int(size * 1.15), int(size * 0.40)
    w, h = right - left + px * 2, bottom - top + py * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill + (255,))
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), (px - left, py - top), mask)
    return s


def make_wallet():
    """A wallet seen from the front: the dark inside behind the opening, and the body with its
    stitching. The flap is drawn separately, because it opens and closes."""
    back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(back).rounded_rectangle((WAL_X0 + 18, HINGE_Y + 4, WAL_X1 - 18, WAL_TOP + 60), radius=26,
                                           fill=(10, 20, 34, 255), outline=(60, 86, 108, 255), width=3)
    body = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    d.rounded_rectangle((WAL_X0, WAL_TOP, WAL_X1, WAL_BOT), radius=38, fill=WALLET_FILL + (255,),
                        outline=WALLET_EDGE + (255,), width=4)
    stitch = (140, 166, 186, 255)
    x0, x1, y1 = WAL_X0 + 18, WAL_X1 - 18, WAL_BOT - 18
    dashed(d, (x0, WAL_TOP + 86), (x0, y1 - 22), stitch)
    dashed(d, (x0 + 22, y1), (x1 - 22, y1), stitch)
    dashed(d, (x1, y1 - 22), (x1, WAL_TOP + 86), stitch)
    return back, body


BOOST = scaled(make_boost(), 1.3)
BOOST_OFF = scaled(make_boost(fill=(58, 70, 86), fg=(150, 160, 175)), 1.3)
WALLET_BACK, WALLET_BODY = make_wallet()


def note_drop(t):
    """How far the note has gone towards the wallet (0 = above it, 1 = inside): down to the
    wallet's mouth, a short beat there so that it is seen going in, then all the way in."""
    if t <= SP_DROP_HOLD:
        return 0.62 * ease_out(clamp01((t - SP_DROP_T) / (SP_DROP_HOLD - SP_DROP_T)))
    return 0.62 + 0.38 * ease_io(clamp01((t - SP_DROP_HOLD - 0.08) / (SP_DROP_END - SP_DROP_HOLD - 0.08)))


def flap_angle(t):
    """0 degrees = closed (the flap hangs over the front), 180 = open (it stands up behind)."""
    if t < SP_OPEN_T:
        return 0.0
    if t < SP_CLOSE_T:
        return 180.0 * smooth((t - SP_OPEN_T) / SP_OPEN_DUR)
    return 180.0 * (1 - smooth((t - SP_CLOSE_T) / SP_CLOSE_DUR))


def draw_flap(img, c):
    """The flap at cos(angle) = c: over the front when c > 0, standing up behind when c < 0."""
    if abs(c) < 0.03:
        return
    x0, x1, r = WAL_X0 - 12, WAL_X1 + 12, 30
    pts = []
    for a in range(180, 271, 15):                       # the rounded top corners
        pts.append((x0 + r + r * math.cos(math.radians(a)), HINGE_Y + r + r * math.sin(math.radians(a))))
    for a in range(270, 361, 15):
        pts.append((x1 - r + r * math.cos(math.radians(a)), HINGE_Y + r + r * math.sin(math.radians(a))))
    for u in np.linspace(0, 1, 25):                     # the curved lower edge, with the snap at its lowest point
        pts.append((x1 + (x0 - x1) * u, HINGE_Y + 62 + (FLAP_DROP - 62) * math.sin(math.pi * u)))
    pts = [(x, HINGE_Y + (y - HINGE_Y) * c) for x, y in pts]
    layer, d = new_layer()
    d.polygon(pts, fill=(FLAP_FILL if c > 0 else FLAP_INSIDE) + (255,))
    d.line(pts + [pts[0]], fill=WALLET_EDGE + (255,), width=4, joint="curve")
    sx, sy, ry = WAL_CX, HINGE_Y + (FLAP_DROP - 40) * c, 17 * abs(c)
    d.ellipse((sx - 17, sy - ry, sx + 17, sy + ry), fill=LIME + (255,))            # the snap
    d.ellipse((sx - 6, sy - 6 * abs(c), sx + 6, sy + 6 * abs(c)), fill=BG + (255,))
    img.alpha_composite(layer)


def scene_spend(t):
    """“আমি হলে এখনই খরচ করতাম না।” - the boost button is crossed out, the card shrinks into the wallet."""
    img = background(t, "plain")
    c = math.cos(math.radians(flap_angle(t)))
    img.alpha_composite(WALLET_BACK)
    if c < 0:
        draw_flap(img, c)
    p = note_drop(t)
    bob = 7 * math.sin(math.tau * t / 0.9) * (1 - clamp01(p / 0.2))   # the note floats until it drops
    size = round(NOTE_SIZE + (NOTE_IN_SIZE - NOTE_SIZE) * smooth(p))   # ... and shrinks as it goes in
    draw_note(img, WAL_CX, NOTE_Y0 + (NOTE_Y1 - NOTE_Y0) * p + bob, size, tilt=-6 * (1 - p))
    settle = 6 * math.sin(math.pi * clamp01((t - SP_DROP_END) / 0.22))   # the wallet takes the weight of the note
    img.alpha_composite(WALLET_BODY, (0, round(settle)))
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
        cx, cy, r = WAL_CX - 96, 1168, 30 * s
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
        fd.line([(cx - 13 * s, cy + 1 * s), (cx - 4 * s, cy + 11 * s), (cx + 15 * s, cy - 10 * s)],
                fill=BG + (255,), width=max(3, int(7 * s)), joint="curve")
        img.alpha_composite(fx)
        draw_text(img, "সঞ্চয়", WAL_CX + 40, 1168 - 34, 64, LIME, 400, "bold")
    return img


# ----------------------------------------------------------------------------- screen (5.4-9.8 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PRODUCT_REAL = SCREEN_DIR / "product_real.jpg"            # the shop's own product photo, when it is added
PRODUCT_EXAMPLE = SCREEN_DIR / "product_example.jpg"      # AI-generated example photo (labelled on screen)
PANEL_X, PANEL_W, PANEL_TOP = 60, 960, 190
INNER_X, INNER_W = 24, 912                                # the posts and the prompt, inside the chat panel
CHAT_BG = (22, 32, 46)                # a quiet navy panel: it used to be a grey slab on the navy background (sixteenth review)
POST_BG = (24, 24, 27)
# The prompt as the user typed it; the square brackets around the product, the price and the shop are
# left out, as in the last cuts. The instruction line that follows in the screenshot
# ("প্রতিটি পোস্ট ২-৩ লাইনের হবে। ...") is not shown.
PROMPT_KEY = "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।"
# The same words in the prompt bubble: three lines, cut into the facts the posts are built from, so
# that they can be set large enough to be read on a phone (fourteenth review; the fifteenth review
# found 41/44 px still too small, so the whole prompt is now 56 px). The shop's name is
# written "Rohan Bag House" here as well, the spelling the posts use; the screenshot has
# "Rohan bag house" and the review asked for one spelling.
# (text, the post that uses it or None, a space after it)
BUBBLE_SEGMENTS = (
    (("পণ্য: handbag", 0, False), (",", None, True), ("দাম: 100 টাকা", 1, False), (",", None, False)),
    (("দোকান: Rohan Bag House", 0, False), (",", None, False)),
    (("ঠিকানা: Muktagacha Mymensingh", 2, False),),
)
BUBBLE_ROWS = tuple("".join(text + (" " if space else "") for text, _, space in row) for row in BUBBLE_SEGMENTS)
# One size for the whole prompt: the request in two lines, the facts in three.
BUBBLE_SIZE = 56
BUBBLE_KEY_LINES = tuple(wrap_text(PROMPT_KEY, BUBBLE_SIZE, "bold", INNER_W - 56))
BUBBLE_PAD = 16
BUBBLE_KEY_PITCH = 72                                    # between the two lines of the request
BUBBLE_KEY_GAP = 10                                      # extra space between the request and the facts
BUBBLE_LINE = 1.50                                       # line height of the fact lines, in em
FACT_UL = 19                                             # the line under a fact, below its baseline: clear of the letters above and below
BUBBLE_H = round(BUBBLE_PAD + baseline_in_mask(BUBBLE_SIZE) + BUBBLE_KEY_PITCH + BUBBLE_KEY_GAP
                 + len(BUBBLE_SEGMENTS) * BUBBLE_LINE * BUBBLE_SIZE + BUBBLE_PAD + FACT_UL + 6)
BUBBLE_Y = 8
COMP_EXTRA = 112                                         # room for the send button under the typed prompt
COMP_H = BUBBLE_H + COMP_EXTRA
TYPE_LINES = [(BUBBLE_KEY_LINES[0], BUBBLE_SIZE, WHITE, "bold", 0.04, 0.40),
              (BUBBLE_KEY_LINES[1], BUBBLE_SIZE, WHITE, "bold", 0.40, 0.52),
              (BUBBLE_ROWS[0], BUBBLE_SIZE, (236, 236, 236), "semibold", 0.54, 0.80),
              (BUBBLE_ROWS[1], BUBBLE_SIZE, (236, 236, 236), "semibold", 0.82, 1.00),
              (BUBBLE_ROWS[2], BUBBLE_SIZE, (236, 236, 236), "semibold", 1.02, 1.22)]
SEND_T, MORPH_DUR = 1.30, 0.34                           # the prompt is sent ...
SEND_BTN_X, SEND_BTN_BOTTOM = INNER_W - 70, 62           # the send button: from the card's left edge, and above its bottom edge
POST_T = (1.74, 2.34, 2.94)                              # ... and the three posts arrive one by one
ROW_H = 42
REQ_Y = BUBBLE_Y + BUBBLE_H + 4
POST_GAP = 4
# What to look for in every post. This is the video's own note, not a line of the prompt: the
# screenshot's prompt does not contain it, and nothing is added to the user's words.
ROW_LABEL = "প্রতিটি পোস্টে:"
ROW_ITEMS = ("পণ্যের নাম", "দাম", "দোকানের নাম", "ঠিকানা")
PHOTO_W, PHOTO_IMG_H = 400, 281                          # the product photo of post 1 ...
PHOTO_LABEL_H = 44                                       # ... and the small strip on it that labels the example
PHOTO_LABEL = "উদাহরণ ছবি · আসল পণ্য নয়"               # the note on the example photo
PREV_GAP = 4
PREV_SIZE, PREV_PAD, PREV_PITCH = 44, 10, 60             # posts 2 and 3: the hook at 44 px, in two lines
PREV_LABEL_SIZE = 30                                     # the label that says this is the hook of the post
PREV_X0 = PREV_PAD + 44 + 14                             # the text starts after the post's number
HOOK_LABELS = {2: "পোস্ট ২-এর হুক", 3: "পোস্ট ৩-এর হুক"}
# The three posts are the AI's own answers to that prompt, as they are in the user's screenshots
# (Screenshot 2026-12-06 081736.png and 081746.png). The one exception is the call to action in
# post 2: "অর্ডার করতে ইনবক্স করুন।" is not in the AI's answer; the reviewer asked for it and the
# user approved it on 2026-12-07. (headline, price line, shop with its address)
POSTS = (
    ("সুন্দর Handbag খুঁজছেন?", "আপনার পছন্দের Handbag মাত্র ১০০ টাকা!",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("আপনার প্রতিদিনের সঙ্গী হোক সুন্দর একটি Handbag!", "দাম মাত্র ১০০ টাকা। অর্ডার করতে ইনবক্স করুন।",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("পছন্দের Handbag নিতে চলে আসুন আমাদের দোকানে!", "মূল্য: মাত্র ১০০ টাকা।",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
)
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 34, CYAN, (14, 30, 46, 245), EDGE)


def badge_sprite(n):
    """The post's number: a lime disc with the Bengali digit."""
    s = Image.new("RGBA", (44, 44), (0, 0, 0, 0))
    ImageDraw.Draw(s).ellipse((0, 0, 43, 43), fill=LIME + (255,))
    draw_text(s, bn(n), 22, 9, 26, BG, 40, "bold")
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
    """The prompt as it stays on screen: the request, then the product, the price, the shop and the
    address. Returns (sprite, [(x0, x1, baseline row, post that uses this fact)])."""
    s = Image.new("RGBA", (INNER_W, BUBBLE_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, INNER_W - 1, BUBBLE_H - 1), radius=24, fill=(18, 18, 18, 255))   # a plain card, no outline
    base = BUBBLE_PAD + baseline_in_mask(BUBBLE_SIZE)
    for i, line in enumerate(BUBBLE_KEY_LINES):
        draw_run(s, line, 28, base, BUBBLE_SIZE, WHITE, "bold")
        base += BUBBLE_KEY_PITCH if i == 0 else BUBBLE_KEY_GAP + BUBBLE_LINE * BUBBLE_SIZE
    facts = []
    for row in BUBBLE_SEGMENTS:
        x = 28
        for text, post, space in row:
            x0 = x
            x = draw_run(s, text, x, base, BUBBLE_SIZE, WHITE if post is not None else SOFT, "semibold")
            if post is not None:
                facts.append((x0, x, base, post))
            x += round(BUBBLE_SIZE * 0.26) if space else 3
        base += BUBBLE_LINE * BUBBLE_SIZE
    return s, facts


def make_post1(product, real):
    """Post 1 in detail: the product photo on the left, the AI's words on the right and the shop's
    address in a bar under them. When the photo is the example, a small strip on the photo itself
    says so (it used to be a wide bar that covered the address)."""
    head, price, addr = POSTS[0]
    pad = 18
    x0 = pad + PHOTO_W + 24
    col = INNER_W - x0 - pad
    head_lines = wrap_text(head, 48, "bold", col)
    price_lines = wrap_text(price, 42, "bold", col)
    y = pad + 44 + 12
    for line in head_lines:
        y += measure(line, 48, "bold")[1] + 14
    for line in price_lines:
        y += measure(line, 42, "bold")[1] + 6
    body_h = max(PHOTO_IMG_H, y - 6 - pad)
    bar_y, bar_h = pad + body_h + 14, 62
    h = bar_y + bar_h + pad
    s = Image.new("RGBA", (INNER_W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, INNER_W - 1, h - 1), radius=24, fill=POST_BG + (255,))
    s.alpha_composite(post_photo(product, real), (pad, pad))
    if not real:
        strip = Image.new("RGBA", (PHOTO_W, PHOTO_LABEL_H), (12, 30, 44, 228))
        strip.alpha_composite(make_info_icon(28), (10, (PHOTO_LABEL_H - 28) // 2))
        draw_text_left(strip, PHOTO_LABEL, 46, (PHOTO_LABEL_H - measure(PHOTO_LABEL, 26, "semibold")[1]) // 2,
                       26, WHITE, PHOTO_W - 56, "semibold")
        corner = Image.new("L", (PHOTO_W, PHOTO_IMG_H), 0)             # the strip keeps the photo's rounded corners
        ImageDraw.Draw(corner).rounded_rectangle((0, 0, PHOTO_W - 1, PHOTO_IMG_H - 1), radius=16, fill=255)
        strip.putalpha(ImageChops.multiply(strip.getchannel("A"),
                                           corner.crop((0, PHOTO_IMG_H - PHOTO_LABEL_H, PHOTO_W, PHOTO_IMG_H))))
        s.alpha_composite(strip, (pad, pad + PHOTO_IMG_H - PHOTO_LABEL_H))
    s.alpha_composite(badge_sprite(1), (x0, pad))
    y = pad + 44 + 12
    for line in head_lines:
        y += draw_text_left(s, line, x0, y, 48, WHITE, col, "bold")[1] + 14
    for line in price_lines:
        y += draw_text_left(s, line, x0, y, 42, LIME, col, "bold")[1] + 6
    d.rounded_rectangle((pad, bar_y, INNER_W - 1 - pad, bar_y + bar_h - 1), radius=20, fill=(12, 30, 44, 255))
    pin = make_pin(40)
    s.alpha_composite(pin, (pad + 16, bar_y + (bar_h - pin.height) // 2))
    addr_size = text_fit(addr, INNER_W - 2 * pad - 32 - pin.width - 14, 40, "semibold")
    draw_text_left(s, addr, pad + 16 + pin.width + 14, bar_y + (bar_h - measure(addr, addr_size, "semibold")[1]) // 2,
                   addr_size, WHITE, INNER_W - 150, "semibold")
    return s


def _hook_lines(n, label_w):
    """The hook of post n in two lines; the first leaves room for the label at the top right."""
    head = POSTS[n - 1][0]
    room = INNER_W - PREV_X0 - PREV_PAD - label_w - 14
    first = ""
    for word in head.split(" "):
        trial = f"{first} {word}".strip()
        if first and measure(trial, PREV_SIZE, "bold")[0] > room:
            break
        first = trial
    return [first, head[len(first):].strip()]


def _hook_block(lines):
    """(height of the two lines, first baseline, second baseline, height of the first line), on the ink."""
    base = baseline_in_mask(PREV_SIZE)
    _, (_l, top1, _r, bottom1) = ink_text(lines[0], PREV_SIZE, "bold")
    _, (_l, _t, _r, bottom2) = ink_text(lines[1], PREV_SIZE, "bold")
    first = base - top1                              # the first baseline, under the top of its ink
    return first + PREV_PITCH + (bottom2 - base), first, first + PREV_PITCH, bottom1 - top1


HOOK_PILLS = {n: pill_sprite(text, PREV_LABEL_SIZE, CYAN, (14, 30, 46, 245), EDGE, pad_x=14, pad_y=6, weight="semibold")
              for n, text in HOOK_LABELS.items()}
HOOK_LINES = {n: _hook_lines(n, HOOK_PILLS[n].width) for n in HOOK_LABELS}
HOOK_BLOCKS = {n: _hook_block(HOOK_LINES[n]) for n in HOOK_LABELS}
PREV_BLOCK_H = round(max(block[0] for block in HOOK_BLOCKS.values()))


def make_preview(n):
    """Post 2 or 3 as a brief preview: its number, the hook (the AI's own headline) in two lines at
    44 px, and a label that says this is the hook of the post. (Review of the seventeenth pass:
    with the price and the address under the headline, the two posts were too small to read on a
    phone; the main point of a small post is its hook. The price and the address are in post 1
    and in the prompt.)"""
    lines, pill = HOOK_LINES[n], HOOK_PILLS[n]
    block_h, base1, base2, first_h = HOOK_BLOCKS[n]
    h = PREV_PAD * 2 + PREV_BLOCK_H
    s = Image.new("RGBA", (INNER_W, h), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, INNER_W - 1, h - 1), radius=24, fill=POST_BG + (255,))
    top = PREV_PAD + (PREV_BLOCK_H - round(block_h)) // 2   # both previews are the same height
    s.alpha_composite(badge_sprite(n), (PREV_PAD, top + (first_h - 44) // 2))      # the number, on the first line
    draw_run(s, lines[0], PREV_X0, top + base1, PREV_SIZE, WHITE, "bold")
    draw_run(s, lines[1], PREV_X0, top + base2, PREV_SIZE, WHITE, "bold")
    s.alpha_composite(pill, (INNER_W - PREV_PAD - pill.width, top + (first_h - pill.height) // 2))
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
    """The photo of post 1, cropped to its frame (the strip that labels the example is drawn by
    make_post1)."""
    if product is None:
        s = Image.new("RGBA", (PHOTO_W, PHOTO_IMG_H), (58, 58, 62, 255))
        draw_text(s, "পণ্যের ছবি এখানে বসবে", PHOTO_W / 2, PHOTO_IMG_H / 2 - 20, 30, SOFT, PHOTO_W - 20, "semibold")
        return rounded_image(s, 14)
    if real:                                        # the shop's own photo: fill the frame, keep its proportions
        return rounded_image(ImageOps.fit(product, (PHOTO_W, PHOTO_IMG_H), Image.LANCZOS).convert("RGBA"), 16)
    w, h = product.size                             # the example photo: the bag, with room under it for the label
    box = (round(0.2442 * w), round(0.2806 * h), round(0.7587 * w), round(0.9277 * h))   # 709 x 497 of 1376 x 768
    return rounded_image(product.crop(box).resize((PHOTO_W, PHOTO_IMG_H), Image.LANCZOS).convert("RGBA"), 16)


SEND_BTN = make_send_button()
BUBBLE, BUBBLE_FACTS = make_bubble()
POST2, POST3 = make_preview(2), make_preview(3)    # posts 2 and 3: the number, the hook in two lines, and the label
PREV_Y3 = POST2.height + PREV_GAP                  # post 3 sits under post 2
POST_Y0 = REQ_Y + ROW_H + 4                        # post 1 in detail ...
_POST_SPRITES = {}


def screen_metrics(post1):
    """(y of post 1, y of the previews, height of the chat panel). The panel is the same from the
    first frame to the last: the composer is at its bottom while the prompt is typed, the prompt
    then moves to its top and the posts fill the space between."""
    prev_y = POST_Y0 + post1.height + POST_GAP
    return POST_Y0, prev_y, prev_y + PREV_Y3 + POST3.height + BUBBLE_Y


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
        if i == 0:
            base += BUBBLE_KEY_PITCH
        elif i == len(BUBBLE_KEY_LINES) - 1:
            base += BUBBLE_KEY_GAP + BUBBLE_LINE * BUBBLE_SIZE
        else:
            base += BUBBLE_LINE * BUBBLE_SIZE


def requirement_row(t, arrived):
    """“প্রতিটি পোস্টে:” and the four things to look for, with the number of posts made so far; the
    ring fills with a check mark when all three posts are there. A sprite, INNER_W x (ROW_H + 8)."""
    row = Image.new("RGBA", (INNER_W, ROW_H + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(row)
    cx, cy, r = ROW_H / 2, (ROW_H + 8) / 2, ROW_H / 2 - 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=LIME + (255,), width=3)
    if arrived == len(POST_T):
        k = min(pop(clamp01((t - POST_T[-1] - 0.25) / 0.3)), 1.1)
        if k > 0.05:
            d.ellipse((cx - r * k, cy - r * k, cx + r * k, cy + r * k), fill=LIME + (255,))
            d.line([(cx - 10 * k, cy + 1 * k), (cx - 3 * k, cy + 8 * k), (cx + 11 * k, cy - 7 * k)],
                   fill=BG + (255,), width=max(3, round(5 * k)), joint="curve")
    size = text_fit(" ".join((ROW_LABEL,) + ROW_ITEMS), INNER_W - ROW_H - 110, 32, "semibold")
    base = cy + size * 0.36
    x = draw_run(row, ROW_LABEL, ROW_H + 14, base, size, SOFT, "semibold") + round(size * 0.45)
    for i, item in enumerate(ROW_ITEMS):
        x = draw_run(row, item, x, base, size, WHITE, "semibold")
        if i < len(ROW_ITEMS) - 1:
            x = draw_run(row, "·", x + round(size * 0.30), base, size, MUTED, "bold") + round(size * 0.30)
    draw_text(row, f"{bn(arrived)}/৩", INNER_W - 34, 13, 27, LIME if arrived else MUTED, 80, "bold")
    return row


def scene_screen(t, shots):
    """“AI দিয়ে দোকানের জন্য তিনটি পোস্ট বিনা খরচে তৈরি করতাম।” - the chat panel is on screen from the
    first frame, with the prompt being typed in its composer; the prompt is sent and stays on
    screen with the product, the price, the shop and the address. Post 1 then arrives in detail
    and posts 2 and 3 as two previews of their hook under it."""
    product, real = shots
    img = background(t, "plain")
    km = ease_io((t - SEND_T) / MORPH_DUR)                 # the composer card becomes the prompt bubble
    grow = [ease_out((t - tp) / 0.34) for tp in POST_T]
    arrived = sum(1 for tp in POST_T if t >= tp)
    if id(shots) not in _POST_SPRITES:
        _POST_SPRITES[id(shots)] = (make_post1(product, real), POST2, POST3)
    post1, post2, post3 = _POST_SPRITES[id(shots)]
    post_y0, prev_y, panel_h = screen_metrics(post1)

    # The panel is drawn from the first frame: the voice starts at 0.05 s, and the panel must not
    # arrive later than the words (fifteenth review).
    panel = Image.new("RGBA", (PANEL_W, panel_h), CHAT_BG + (255,))
    pd = ImageDraw.Draw(panel, "RGBA")
    if km >= 1:                                             # the prompt, once it has arrived at the top
        panel.alpha_composite(BUBBLE, (INNER_X, BUBBLE_Y))
    ra = smooth((t - SEND_T - 0.16) / 0.26)                # the note appears once the prompt has moved up
    if ra > 0:
        panel.alpha_composite(faded(requirement_row(t, arrived), ra), (INNER_X, REQ_Y - 4))
    for x0, x1, yb, post in BUBBLE_FACTS:                  # the fact a post was built from
        a = smooth((t - POST_T[post] - 0.15) / 0.3)
        if a > 0:
            pd.line((INNER_X + x0, BUBBLE_Y + yb + FACT_UL, INNER_X + x0 + (x1 - x0) * a, BUBBLE_Y + yb + FACT_UL),
                    fill=CYAN + (255,), width=5)
    if grow[0] > 0:                                        # post 1 in detail ...
        comp(panel, faded(post1, grow[0]), INNER_X, post_y0 + 36 * (1 - grow[0]))
    for i, p, py in ((1, post2, prev_y), (2, post3, prev_y + PREV_Y3)):   # ... then posts 2 and 3, one line each
        if grow[i] > 0:
            comp(panel, faded(p, grow[i]), INNER_X, py + 36 * (1 - grow[i]))
    mask = Image.new("L", (PANEL_W, panel_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, PANEL_W - 1, panel_h - 1), radius=34, fill=255)
    panel.putalpha(ImageChops.multiply(panel.getchannel("A"), mask))
    img.alpha_composite(panel, (PANEL_X, PANEL_TOP))       # no outline: the panel and the posts are plain cards
    img.alpha_composite(SCREEN_CHIP, (PANEL_X + PANEL_W - SCREEN_CHIP.width - 36, PANEL_TOP - SCREEN_CHIP.height // 2))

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
        # The composer sits at the bottom of the panel while the prompt is typed; when it is sent
        # it moves up to the top of the panel and becomes the prompt bubble.
        cx = PANEL_X + INNER_X + INNER_W / 2
        cy = lerp(PANEL_TOP + panel_h - BUBBLE_Y - COMP_H / 2, PANEL_TOP + BUBBLE_Y + BUBBLE_H / 2, km)
        put(img, card, cx, cy)
        tr = (t - SEND_T) / 0.4                            # tap on the send button
        if 0 < tr < 1:
            # The ripple stays where the tap was, at the bottom of the panel, and is kept small
            # enough to stay inside it. It used to travel with the prompt and fall across the
            # address line while the prompt moved up (review of the eighteenth pass).
            fx, fd = new_layer()
            bx = PANEL_X + INNER_X + SEND_BTN_X
            by = PANEL_TOP + panel_h - BUBBLE_Y - SEND_BTN_BOTTOM
            r = 46 + 24 * tr
            fd.ellipse((bx - r, by - r, bx + r, by + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
            img.alpha_composite(fx)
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
FRAME_ALPHA = 0.42                     # the frame round the picked post: a quiet outline (the review found it too loud)
PLOT_L, PLOT_R = 100, 980
BASE_Y = 1160                          # the bars stand on this line
BAR_MAX_H = 600                        # the tallest bar (10 messages)
GROUP_CX = (250, 540, 830)
BAR_W, BAR_GAP = 116, 16
NUM_GAP = 12                           # between the top of a bar and the number above it
GROW_T = (0.10, 0.34, 0.58)            # step 1: the posts go out one by one, their bars grow from the baseline
GROW_DUR = 0.50
# Line 4 starts VOICE_T into the scene: "যে পোস্টে বেশি অর্ডার আসে" ends at 1.22 s, "এবং প্রাথমিক
# হিসাবেও লাভের সুযোগ থাকে" runs 1.42-3.60 s, "১০০ টাকা শুধু সেটিতেই বুস্ট করতাম" 3.80-5.84 s.
SEL_T = VOICE_T["boost"] + 0.95        # step 2: post 1 is picked, it has the most orders
SEL_FADE = 0.50                        # its frame comes in slowly, so that the pick can be followed (seventeenth review)
CHECK_T, CHECK_DUR = SEL_T + 0.25, 0.50   # ... and its check mark pops a moment later
CALC_T = VOICE_T["boost"] + 2.45       # step 3: the chart leaves (seventeenth review: it is held 0.6 s longer), the sample calculation takes its place
TERM_T = tuple(CALC_T + d for d in (0.30, 0.62, 0.94))          # ... its three amounts, one by one
NOTE_T = VOICE_T["boost"] + 3.85       # the 100 taka is marked as the voice says "১০০ টাকা"
REST_T = VOICE_T["boost"] + 4.45       # ... then what is left
FOOT_T = VOICE_T["boost"] + 4.85       # ... and what this example does not count
FOOT_MARK_T = VOICE_T["boost"] + 5.75  # the words "not yet deducted" are underlined
STEP_LABELS = ("১ · পোস্ট প্রকাশ ও ফলাফল", "২ · সবচেয়ে বেশি অর্ডার", "৩ · ১০০ টাকা বুস্টের হিসাব")
STEP_T = (0.0, SEL_T, CALC_T)          # only the current step is on screen
STEP_Y = 230
EXAMPLE_TAG = pill_sprite("উদাহরণ · নমুনা সংখ্যা", 38, SOFT, (14, 30, 46, 235), EDGE, pad_x=22, pad_y=6, weight="semibold")
# The sample calculation for post 1: the orders it had before any boost, at 100 taka each, 50 taka
# paid for each bag, and the 100 taka that is still to be spent on the boost. It is not a result of
# the boost, and what is left is not called profit: packaging, delivery and other costs are not
# part of this example, and their real amounts are not known. The first number is what the
# confirmed orders would bring in if they all go through (an order can still be cancelled), so it
# is the potential value of the orders, not sales.
# The review of the nineteenth pass asked for the order of events to be plain on screen: the chart
# says that its results come before the boost (PREBOOST_NOTE), and the 100 taka is called the
# potential cost of the boost, so that nobody reads the five orders as the result of the boost.
_ORDERS = RESP[0][1]
_SALES, _COST, _AD = _ORDERS * 100, _ORDERS * 50, 100
# (label, where the number comes from, the amount, colour)
LEDGER_ROWS = (("অর্ডারের মূল্য", f"{bn(_ORDERS)}টি অর্ডার × {bn(100)} টাকা", f"৳{bn(_SALES)}", WHITE),
               ("পণ্যের খরচ", f"{bn(_ORDERS)}টি ব্যাগ × {bn(50)} টাকা", f"−৳{bn(_COST)}", WHITE),
               ("বিজ্ঞাপন", f"{bn(100)} টাকা বুস্টের সম্ভাব্য খরচ", f"−৳{bn(_AD)}", CYAN))
LEDGER_REST = ("প্রাথমিক অবশিষ্ট", f"৳{bn(_SALES - _COST - _AD)}")   # "প্রাথমিক": what the voice says, and not a confirmed profit
LEDGER_TITLE = "নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ"
LEDGER_NOTE = "অর্ডার বাতিল, প্যাকেজিং ও ডেলিভারির\nখরচ এখনো বাদ দেওয়া হয়নি।"   # two lines at 54 px; the card title already says "নমুনা হিসাব"
CALC_X, CALC_Y, CALC_W = 70, 346, 940    # the whole group sits a little lower (sixteenth review)
ROW_X0, ROW_X1 = CALC_X + 56, CALC_X + CALC_W - 56
LEDGER_Y = tuple(CALC_Y + d for d in (229, 376, 523))   # the three amounts; the rows are 5 % taller than before
DIV_Y = CALC_Y + 605                    # the line above what is left
REST_Y = CALC_Y + 687
FOOT_Y, FOOT_STEP = CALC_Y + 800, 76    # the note under the calculation, in two lines
AMOUNT_W = 420
# The card is no taller than what is in it: it starts with its title (HEAD_H) and grows by one row
# every time a number arrives (LEDGER_ROW_H below the row's centre), then by what is left, then by
# the note.
HEAD_H, LEDGER_ROW_H = 128, 78
LEAD, EDGE_MOVE = 0.22, 0.20           # the card's edge starts moving this long before its row, and has arrived before the row is seen
REST_BOTTOM = DIV_Y + 166


def make_selected_label():
    """“✓ পোস্ট ১”: the post that is picked - the check mark is lime, the name stays white."""
    mask, (left, top, right, bottom) = ink_text("পোস্ট ১", 46, "bold")
    r = 26
    w, h = 2 * r + 12 + right - left, max(2 * r, bottom - top)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    cx, cy = r, h / 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BG + (255,), outline=LIME + (255,), width=3)   # a ring, not a bright disc
    d.line([(cx - 12, cy + 1), (cx - 4, cy + 10), (cx + 13, cy - 9)], fill=LIME + (255,), width=6, joint="curve")
    s.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (2 * r + 12 - left, (h - (bottom - top)) // 2 - top), mask)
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


LEGEND_SIZE = 40                      # the legend and the sample tag must be readable on a phone (fifteenth review)


def make_legend():
    """The two series of the chart, top right of the plot."""
    items = (("ইনবক্স", CYAN, INBOX_ALPHA), ("নিশ্চিত অর্ডার", LIME, 255))
    size, box = LEGEND_SIZE, LEGEND_SIZE + 2
    boxes = [ink_text(t, size, "semibold") for t, _, _ in items]
    w = sum(box + 12 + (r - l) for _, (l, _, r, _) in boxes) + 34
    h = max(b - t for _, (_, t, _, b) in boxes) + 10
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    x = 0
    for (m, (l, t, r, b)), (text, col, a) in zip(boxes, items):
        d.rounded_rectangle((x, (h - box) // 2, x + box - 1, (h + box) // 2 - 1), radius=7, fill=col + (a,))
        s.paste(Image.new("RGBA", m.size, SOFT + (255,)), (x + box + 12 - l, (h - (b - t)) // 2 - t), m)
        x += box + 12 + (r - l) + 34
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
TITLE_SPRITE = text_sprite(LEDGER_TITLE, text_fit(LEDGER_TITLE, CALC_W - 112 - SELECTED_LABEL.width, 40, "bold"),
                           CYAN, "bold", shadow=False)[0]
LEGEND = make_legend()
INFO_ICON = make_info_icon(36)
def _plain(text, size, color, weight="semibold"):
    """(sprite, pad) of text without the dark glow, for text that sits on a panel."""
    return text_sprite(text, size, color, weight, shadow=False)


PREBOOST_NOTE = "বুস্ট দেওয়ার আগের পরীক্ষামূলক ফলাফল"      # what the chart shows: the results before any boost
PREBOOST_SPRITE, PREBOOST_PAD = _plain(PREBOOST_NOTE, 40, SOFT)
PREBOOST_Y = 372                                             # above the legend, under the step chip


ROW_SPRITES = [(_plain(label, 42, WHITE), _plain(sub, 32, MUTED),
                _plain(amount, text_fit(amount, AMOUNT_W, 84, "bold"), col, "bold"))
               for label, sub, amount, col in LEDGER_ROWS]
REST_LABEL = _plain(LEDGER_REST[0], 48, LIME, "bold")
REST_AMOUNT = _plain(LEDGER_REST[1], text_fit(LEDGER_REST[1], AMOUNT_W, 96, "bold"), LIME, "bold")
FOOT_SIZE = 56                         # the warning must be read: bigger than the rows above it (fifteenth review)
FOOT_LINES = LEDGER_NOTE.split("\n")
FOOT_SPRITES = [_plain(line, FOOT_SIZE, WHITE) for line in FOOT_LINES]
CALC_BOTTOM = FOOT_Y + FOOT_STEP + FOOT_SPRITES[-1][0].height - FOOT_SPRITES[-1][1] + 36   # the underline, then the card's edge
GROUP_LABELS = [text_sprite(f"পোস্ট {bn(i + 1)}", 46, WHITE, "bold", shadow=False)[0] for i in range(3)]


def chart_layer(t):
    """The three posts with their results: two bars each, the numbers and the post's name."""
    layer, d = new_layer()
    sel = smooth((t - SEL_T) / SEL_FADE)                 # step 2: post 1 is picked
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
        series = ((cx - BAR_GAP / 2 - BAR_W, inbox, CYAN, INBOX_ALPHA, 46, "semibold", CYAN),
                  (cx + BAR_GAP / 2, orders, LIME, 255, 72, "bold", LIME))   # all three posts look alike
        for x, val, col, a, size, weight, num_col in series:
            h = BAR_MAX_H * val / 10 * grow
            if h >= 2:
                d.rounded_rectangle((x, BASE_Y - h, x + BAR_W - 1, BASE_Y - 1), radius=min(12, h / 2), fill=col + (a,))
            num, pad = text_sprite(bn(val), size, num_col if val else SOFT, weight, shadow=False)
            put(layer, num, x + BAR_W / 2, BASE_Y - h - NUM_GAP - (num.height / 2 - pad), clamp01(grow * 1.6))   # the same gap under every number
        ly = BASE_Y + 20 + GROUP_LABELS[i].height / 2
        if i == 0:                                         # "পোস্ট ১" becomes "✓ পোস্ট ১" in lime
            put(layer, GROUP_LABELS[0], cx, ly, 1 - sel)
            put(layer, SELECTED_LABEL, cx, BASE_Y + 20 + SELECTED_LABEL.height / 2, sel)
        else:                                              # the other two stay as they are
            put(layer, GROUP_LABELS[i], cx, ly)
    put(layer, LEGEND, PLOT_R - LEGEND.width / 2, 505, smooth((t - 0.3) / 0.3))   # inside the plot, right above the bars
    put(layer, PREBOOST_SPRITE, PLOT_R - PREBOOST_SPRITE.width / 2 + PREBOOST_PAD, PREBOOST_Y,
        smooth((t - 0.3) / 0.3))                              # the results are from before the boost (twentieth pass)
    if sel > 0:                                            # a quiet lime frame and the check mark
        x0, x1 = GROUP_CX[0] - 150, GROUP_CX[0] + 150
        y0, y1 = BASE_Y - BAR_MAX_H - 96, BASE_Y + 20 + GROUP_LABELS[0].height + 18
        d.rounded_rectangle((x0, y0, x1, y1), radius=30, outline=LIME + (int(255 * FRAME_ALPHA * sel),), width=2)
        r = 24 * min(pop((t - CHECK_T) / CHECK_DUR), 1.1)   # the check mark stays, as a ring with a tick (no bright disc)
        if r > 2:
            cx, cy = x1 - 4, y0 + 4
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BG + (255,), outline=LIME + (255,), width=3)
            d.line([(cx - 10 * r / 24, cy + 1 * r / 24), (cx - 3 * r / 24, cy + 8 * r / 24), (cx + 11 * r / 24, cy - 7 * r / 24)],
                   fill=LIME + (255,), width=max(3, int(5 * r / 24)), joint="curve")
    return layer


def ledger_bottom(t):
    """The lower edge of the calculation card: it starts with its title and grows by one row every
    time a number arrives, then by what is left, then by the note. The edge starts moving LEAD
    seconds before its row and has arrived before the row begins to fade in, so that nothing is
    ever shown outside the card (the "what is left" strip used to show below the edge for a few
    frames, fifteenth review)."""
    bottom = CALC_Y + HEAD_H
    for y, tt in zip(LEDGER_Y, TERM_T):
        bottom += (y + LEDGER_ROW_H - bottom) * smooth((t - tt + LEAD) / EDGE_MOVE)
    bottom += (REST_BOTTOM - bottom) * smooth((t - REST_T + LEAD) / EDGE_MOVE)
    bottom += (CALC_BOTTOM - bottom) * smooth((t - FOOT_T + LEAD) / EDGE_MOVE)
    return round(bottom)


def calc_layer(t):
    """The sample calculation for the picked post: three amounts, then what is left, then the costs
    that this example does not count. The card grows with them."""
    layer, d = new_layer()
    d.rounded_rectangle((CALC_X, CALC_Y, CALC_X + CALC_W - 1, ledger_bottom(t) - 1), radius=34,
                        fill=PANEL + (255,), outline=EDGE + (255,), width=2)
    put(layer, SELECTED_LABEL, CALC_X + 44 + SELECTED_LABEL.width / 2, CALC_Y + 80)   # the same post as in the chart
    put(layer, TITLE_SPRITE, CALC_X + 44 + SELECTED_LABEL.width + 24 + TITLE_SPRITE.width / 2, CALC_Y + 80)
    for i, ((label, lp), (sub, sp), (amount, ap)) in enumerate(ROW_SPRITES):
        a = smooth((t - TERM_T[i]) / 0.28)
        if a <= 0:
            continue
        y = LEDGER_Y[i] + 18 * (1 - a)
        put(layer, label, ROW_X0 - lp + label.width / 2, y - 21, a)                    # the left edges of the inks line up
        put(layer, sub, ROW_X0 - sp + sub.width / 2, y + 34, a)
        put(layer, amount, ROW_X1 + ap - amount.width / 2 + 30 * (1 - a), y, a)       # ... and so do the right edges
    na = smooth((t - NOTE_T) / 0.3)                        # the 100 taka: the whole ad budget
    if na > 0:
        amount, ap = ROW_SPRITES[2][2]
        ax = ROW_X1 + ap - amount.width / 2
        d.line((ax - amount.width / 2 + ap + 20, LEDGER_Y[2] + 59, ax + amount.width / 2 - ap - 20, LEDGER_Y[2] + 59),
               fill=CYAN + (int(255 * na),), width=6)
        bob = 3 * math.sin(math.tau * (t - NOTE_T) / 1.5)
        put(layer, scaled(note_sprite(42), 0.8 + 0.2 * pop(clamp01((t - NOTE_T) / 0.3))), ax - 256,
            LEDGER_Y[2] - 24 * (1 - na) + bob, na)
    a = smooth((t - REST_T) / 0.3)                         # what is left
    if a > 0:
        d.line((ROW_X0, DIV_Y, ROW_X1, DIV_Y), fill=EDGE + (int(255 * a),), width=3)
        d.rounded_rectangle((ROW_X0 - 22, DIV_Y + 19, ROW_X1 + 22, DIV_Y + 147), radius=24,
                            fill=(40, 60, 30, int(255 * a)))
        s = 1 + 0.10 * math.sin(math.pi * clamp01((t - REST_T) / 0.34))
        label, lp = REST_LABEL
        amount, ap = REST_AMOUNT
        put(layer, scaled(label, s), ROW_X0 - lp + label.width / 2, REST_Y, a)
        put(layer, scaled(amount, s), ROW_X1 + ap - amount.width / 2, REST_Y, a)
    fa = smooth((t - FOOT_T) / 0.3)                        # the costs that this example does not count
    if fa > 0:
        y = FOOT_Y + 10 * (1 - fa)
        put(layer, INFO_ICON, CALC_X + 29, y + FOOT_SPRITES[0][0].height / 2, fa)   # the icon sits in the card's margin, the text lines up with the rows
        for k, (sprite, pad) in enumerate(FOOT_SPRITES):
            put(layer, sprite, ROW_X0 - pad + sprite.width / 2, y + k * FOOT_STEP + sprite.height / 2, fa)
        ma = smooth((t - FOOT_MARK_T) / 0.55)              # "... not yet deducted" is underlined
        if ma > 0:
            sprite, pad = FOOT_SPRITES[-1]
            x0 = ROW_X0
            uy = y + (len(FOOT_SPRITES) - 1) * FOOT_STEP + sprite.height - pad + 14   # just under the last line
            d.line((x0, uy, x0 + (sprite.width - 2 * pad) * ma, uy), fill=CYAN + (255,), width=5)
    return layer


CAP_RIDE = 85                         # in the calculation the caption's centre rides this far under the card's lower edge
CAPTION_CY_CALC = 1415                # ... and this is where it rests under the card at its full height (inside the safe area)


def boost_caption_cy(t):
    """Where the voice line sits in the boost scene: under the chart, then riding on the lower edge
    of the calculation card, so that it is always just under the card and the space between them
    is never empty (fifteenth review)."""
    return min(CAPTION_CY_CALC, ledger_bottom(t) + CAP_RIDE)


def scene_boost(t, shots):
    """“যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেই পোস্টেই বুস্ট করতাম।”
    - step 1: the three posts go out one by one and their results rise as bars (sample numbers);
    step 2: the one with the most orders is picked; step 3: the chart leaves and a sample
    calculation shows what is left before the costs that are not counted."""
    img = background(t, "plain")
    cur = max(i for i in range(3) if t >= STEP_T[i])          # the chip names the current step
    a = smooth((t - STEP_T[cur]) / 0.22)
    chip = STEP_CHIPS[cur]
    put(img, chip, 70 + chip.width / 2, STEP_Y + 10 * (1 - a), a)
    if cur > 0 and a < 1:
        prev = STEP_CHIPS[cur - 1]
        put(img, prev, 70 + prev.width / 2, STEP_Y, 1 - a)
    put(img, EXAMPLE_TAG, 1016 - EXAMPLE_TAG.width / 2, STEP_Y, smooth(t / 0.3))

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


# ----------------------------------------------------------------------------- ask (17.0-22.6 s)
ASK_L0 = text_sprite("ডিজিটাল মার্কেটিংয়ের জন্য", 72, SOFT, "semibold")[0]     # what the 100 taka is for
ASK_SIZE = 112
_a, _ap = text_sprite("১০০ টাকা", ASK_SIZE, LIME, "bold")
_b, _bp = text_sprite("পেলে তুমি", ASK_SIZE, WHITE, "semibold")
ASK_L1 = Image.new("RGBA", (_a.width + _b.width + 22, max(_a.height, _b.height)), (0, 0, 0, 0))
ASK_L1.alpha_composite(_a, (0, (_b.height - _a.height) // 2))
ASK_L1.alpha_composite(_b, (_a.width + 22, (_a.height - _b.height) // 2))
ASK_Q, _ASK_Q_PAD = text_sprite("কী করতে", 210, LIME, "semibold")
ASK_QY = 975                         # centre line of the big question
ASK_MARK_SIZE = 220
ASK_MARK, _ASK_MARK_PAD = text_sprite("?", ASK_MARK_SIZE, LIME, "semibold")
_ASK_BASELINE = sprite_baseline("কী করতে", 210, _ASK_Q_PAD, "semibold")
_ASK_MARK_BASELINE = sprite_baseline("?", ASK_MARK_SIZE, _ASK_MARK_PAD, "semibold")
ASK_MARK_CY = ASK_QY - ASK_Q.height / 2 + _ASK_BASELINE - (_ASK_MARK_BASELINE - ASK_MARK.height / 2)
_aq_mask = shaped_mask("কী করতে", 210, "semibold")
_aq0, _aq1 = ink_box(_aq_mask)[0], ink_box(_aq_mask)[2]
_am_mask = shaped_mask("?", ASK_MARK_SIZE, "semibold")
_am0, _am1 = ink_box(_am_mask)[0], ink_box(_am_mask)[2]
ASK_INK_W = (_aq1 - _aq0) + MARK_GAP + (_am1 - _am0)
ASK_QX = W / 2 - ASK_INK_W / 2 - _aq0             # left edge of the mask of "কী করতে"
ASK_MARK_CX = mark_cx(ASK_QX + _aq1, ASK_MARK, _ASK_MARK_PAD, _am_mask, MARK_GAP)
ASK_L0_Y, ASK_L1_Y, ASK_CTA_Y = 565, 720, 1275
# The voice (line 5, 4.38 s) says "ডিজিটাল মার্কেটিংয়ের জন্য" 0.08-1.57 s, "১০০ টাকা পেলে তুমি"
# 1.72-2.84 s, "কী করতে?" 2.95-3.45 s and "কমেন্টে বলো" 3.92-4.46 s. Three steps: what the money is
# for, then the question, then the button. The question comes 0.47 s before the voice reaches it,
# so that it is complete on screen sooner (fifteenth review; it used to come at 1.72 s).
ASK_STEP = tuple(VOICE_T["ask"] + d for d in (0.08, 1.25, 3.92))
ASK_Q_PULSE = VOICE_T["ask"] + 2.95    # "কী করতে?" pulses when the voice reaches it


def make_cta(lit=0):
    """The one call to action: a lime pill with a comment bubble whose three dots take turns."""
    mask, (left, top, right, bottom) = ink_text("কমেন্টে বলো", 74, "bold")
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
        r = 7 if k == lit - 1 else 5                              # one dot is lit at a time
        cx, cy = x0 + icon_w / 2 + k * 17, (y0 + y1) / 2
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
    s.paste(Image.new("RGBA", mask.size, BG + (255,)), (40 + icon_w + 18 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


ASK_CTA = [make_cta(lit) for lit in range(4)]


def scene_ask(t):
    """“ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা পেলে তুমি কী করতে? কমেন্টে বলো।” - three steps with the voice:
    what the money is for, the question, then the comment button. The voice ends at 4.46 s and
    the picture holds for 1.1 s more: the button breathes, the dots in its bubble take turns and
    the question mark rocks, so the last second is not a still."""
    img = background(t, "glow")
    a = smooth((t - ASK_STEP[0]) / 0.30)                          # step 1: what the money is for
    put(img, ASK_L0, W / 2, ASK_L0_Y + 30 * (1 - a), a)
    k = clamp01((t - ASK_STEP[1]) / 0.32)                         # step 2: the question, with a small pop
    if k > 0:
        s = 0.86 + 0.14 * pop(k)                                  # the review asked for a small pop, nothing more
        kk = s * (1 + bump(t, ASK_Q_PULSE, amp=0.05))
        put(img, scaled(ASK_L1, s), W / 2, ASK_L1_Y, clamp01(k * 3))
        put(img, scaled(ASK_Q, kk), ASK_QX + _aq_mask.width / 2, ASK_QY, clamp01(k * 3))
        put(img, scaled(rotated(ASK_MARK, 3 * math.sin(math.tau * t / 1.3)), kk), ASK_MARK_CX, ASK_MARK_CY, clamp01(k * 3))
    k = clamp01((t - ASK_STEP[2]) / 0.32)                         # step 3: the button
    if k > 0:
        pulse = 1 + bump(t, ASK_STEP[2] + 0.34, dur=0.40, amp=0.10) + 0.025 * math.sin(math.tau * t / 1.1)
        cta = ASK_CTA[1 + int(t * 3.2) % 3]                       # the dots in the bubble take turns
        put(img, scaled(cta, (0.7 + 0.3 * pop(k)) * pulse), W / 2, ASK_CTA_Y + 24 * (1 - smooth(k)), clamp01(k * 3))
        tr = (t - ASK_STEP[2]) / 0.5                              # a tap on the button as the voice says "কমেন্টে বলো"
        if 0 < tr < 1:
            fx, fd = new_layer()
            r = 60 + 150 * tr
            fd.rounded_rectangle((W / 2 - 288 - r, ASK_CTA_Y - 55 - r * 0.42, W / 2 + 288 + r, ASK_CTA_Y + 55 + r * 0.42),
                                 radius=55 + r * 0.42, outline=WHITE + (int(200 * (1 - tr)),), width=6)
            img.alpha_composite(fx)
    return img


# ----------------------------------------------------------------------------- assembly
def draw_caption(img, text, cy=CAPTION_CY, alpha=1.0):
    """The voice line under the scene: white text with a soft shadow, no box."""
    if alpha <= 0.004:
        return img
    mask, (left, top, right, bottom) = ink_text(text, CAPTION_SIZE, "semibold")
    x, y = (W - (right - left)) // 2 - left, cy - (bottom - top) // 2 - top
    glow = mask.filter(ImageFilter.GaussianBlur(8))
    if alpha < 0.999:
        glow = glow.point(lambda v: int(v * alpha))
        mask = mask.point(lambda v: int(v * alpha))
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
                if name == "boost" and t >= CALC_T:
                    # the chart leaves: its caption goes with it, and the line reappears under the card
                    img = draw_caption(img, text, boost_caption_cy(t), smooth((t - CALC_T - 0.18) / 0.16))
                    if t < CALC_T + 0.08:
                        img = draw_caption(img, text, CAPTION_CY, 1 - smooth((t - CALC_T) / 0.08))
                else:
                    img = draw_caption(img, text, CAPTION_CY_SCENE.get(name, CAPTION_CY))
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

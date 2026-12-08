#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: hook, spend, AI-chat screen, results chart and closing question.

Timeline (22.7 s, see timeline.py): hook 2.9 s | spend 2.3 s | screen 5.7 s | boost 6.8 s | ask 5.0 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the 2D scenes only, no captions
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 2.9 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264 at 8 Mbps (YouTube's recommended upload bitrate for 1080p30),
no audio; the voice is mixed by mix_100taka_tts.py.

Every scene has its own layout (tenth review): the hook is big type and the note on a dotted
background, the spend scene crosses out the boost button, the screen scene is a chat (the prompt,
then post 1 large with the product photo and posts 2-3 as previews), the boost scene is a bar chart
that is read in three steps (the results -> the post with the most orders -> the sample
calculation), and the closing scene is the question with one call to action. No mouse cursor is
drawn anywhere.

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
import random
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timeline import DURATION, SCENES  # noqa: E402
from render_short import BG, CORAL, CYAN, LIME, MUTED, PANEL2, WHITE, pop, smooth  # noqa: E402
from type_bn import (draw_text, draw_text_left, ease_out, ink_bounds, ink_box, ink_text, measure,  # noqa: E402
                     paste_centered, pill_sprite, shaped_mask, sprite_baseline, text_fit, text_sprite)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
CAPTION_SIZE, CAPTION_Y = 46, 1262
SOFT = (214, 224, 234)

CAP_SPEND = "আমি হলে এখনই খরচ করতাম না।"
CAP_SCREEN = "AI দিয়ে দোকানের জন্য তিনটি পোস্ট\nবিনা খরচে তৈরি করতাম।"
# (start time in the scene, text): the second half of the sentence starts when the voice reaches the comma
CAP_BOOST = ((0.0, "যে পোস্টে বেশি অর্ডার আসে এবং\nপ্রাথমিক হিসাবেও লাভের সুযোগ থাকে,"),
             (3.80, "১০০ টাকা শুধু সেটিতেই\nবুস্ট করতাম।"))

_TOP = np.array((9, 20, 35), dtype=float)
_BOTTOM = np.array((5, 11, 22), dtype=float)
_RAMP = np.linspace(0, 1, H)[:, None, None]
_GRADIENT = np.repeat((_TOP * (1 - _RAMP) + _BOTTOM * _RAMP).astype(np.uint8), W, axis=1)


def _glow_layer():
    """A soft light behind the closing question (used instead of the dot grid)."""
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / 780.0, (yy - 900) / 900.0)
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    layer[..., 0], layer[..., 1], layer[..., 2] = 58, 132, 120
    layer[..., 3] = (np.clip(1 - r, 0, 1) ** 2 * 74).astype(np.uint8)
    return Image.fromarray(layer, "RGBA")


_GLOW = _glow_layer()


def clamp01(x):
    return max(0.0, min(1.0, x))


def background(t, style="dots"):
    """The dark gradient. "dots" adds the slowly drifting dot grid (the first part of the video
    only), "glow" a soft light behind the closing question, "plain" nothing."""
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


def make_note(scale=1.0):
    """A drawn 100-taka note icon (an illustration, not a picture of a real note)."""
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
    mask = shaped_mask("১০০", int(74 * scale), "bold")
    left, top, right, bottom = ink_box(mask)      # centre what is drawn, not the mask
    s.paste(Image.new("RGBA", mask.size, LIME + (255,)),
            ((w - (right - left)) // 2 - left, (h - (bottom - top)) // 2 - top), mask)
    return s


def make_boost(label="বুস্ট", size=66, fill=(35, 116, 225), fg=WHITE):
    mask, (left, top, right, bottom) = ink_text(label, size, "bold")
    px, py = int(size * 1.15), int(size * 0.40)
    w, h = right - left + px * 2, bottom - top + py * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill + (255,))
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), (px - left, py - top), mask)
    return s


def make_pocket(label="পকেট", scale=1.0, lip=0.42):
    """A pocket: the back is its inside, the front panel (which starts at `lip` of the height) hides
    whatever is put in, so the note visibly goes in behind it."""
    w, h = int(520 * scale), int(280 * scale)
    top = int(h * lip)
    back = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(back).rounded_rectangle((0, 0, w - 1, h - 1), radius=int(36 * scale), fill=(12, 24, 40, 255),
                                           outline=(46, 77, 91, 255), width=3)
    front = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(front)
    d.rounded_rectangle((0, top, w - 1, h - 1), radius=int(36 * scale), fill=PANEL2 + (255,),
                        outline=(64, 96, 118, 255), width=4)
    for x in range(int(44 * scale), w - int(44 * scale), int(28 * scale)):
        d.line((x, top + int(38 * scale), x + int(14 * scale), top + int(38 * scale)), fill=(120, 150, 170, 255), width=3)
    draw_text(front, label, w / 2, top + int(84 * scale), int(46 * scale), WHITE, w - 40, "bold")
    return back, front


def make_cross():
    """The two red strokes that cross out the boost button (drawn in one go)."""
    w, h = 460, 210
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.line((30, 30, w - 30, h - 30), fill=CORAL + (255,), width=26)
    d.line((w - 30, 30, 30, h - 30), fill=CORAL + (255,), width=26)
    return s


def star_points(cx, cy, r):
    k = r * 0.34
    return [(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
            (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)]


BOOST = make_boost()
BOOST_OFF = make_boost(fill=(58, 70, 86), fg=(150, 160, 175))
POCKET_BACK, POCKET_FRONT = make_pocket("পকেটে রাখলাম", 1.25)
CROSS = make_cross()

_rng = random.Random(11)
SPARKLES = [(_rng.uniform(40, W - 40), _rng.uniform(0, H), _rng.uniform(30, 80), _rng.uniform(0, math.tau),
             _rng.uniform(2.5, 5), _rng.choice((LIME, CYAN, WHITE))) for _ in range(14)]


# ----------------------------------------------------------------------------- hook (0-2.9 s)
def mark_cx(ink_right, sprite, pad, mask, gap):
    """Centre x for a "?" sprite so that its ink starts `gap` px after the ink of the word before it."""
    left, _ = ink_bounds(mask)
    return ink_right + gap - left - pad + sprite.width / 2


MARK_GAP = 16            # space between the ink of a word and its "?" (the review asked for a tight "টাকা?")

HOOK_NOTE = make_note(2.1)
HOOK_L1 = text_sprite("ডিজিটাল মার্কেটিংয়ে", 104, CYAN, "bold")[0]
HOOK_BIG, _BIG_PAD = text_sprite("১০০ টাকা", 216, LIME, "bold")
HOOK_MARK_SIZE = 204
HOOK_MARK, _HOOK_MARK_PAD = text_sprite("?", HOOK_MARK_SIZE, LIME, "bold")
_big_mask = shaped_mask("১০০ টাকা", 216, "bold")
_big_w, _big_h = _big_mask.size
_b0, _b1 = ink_bounds(_big_mask)
_hm_mask = shaped_mask("?", HOOK_MARK_SIZE, "bold")
_m0, _m1 = ink_bounds(_hm_mask)
BIG_TOTAL = (_b1 - _b0) + MARK_GAP + (_m1 - _m0)       # the line is centred by what is drawn, not by the masks
BIG_X0 = (W - BIG_TOTAL) / 2                            # left edge of the ink of "১০০ টাকা"
BIG_CX = BIG_X0 - _b0 + _big_w / 2
BIG_MARK_CX = mark_cx(BIG_X0 + (_b1 - _b0), HOOK_MARK, _HOOK_MARK_PAD, _hm_mask, MARK_GAP)
BIG_Y, L1_Y = 1070, 866
BIG_BASELINE = sprite_baseline("১০০ টাকা", 216, _BIG_PAD)                 # row of the baseline inside HOOK_BIG
_HOOK_MARK_BASELINE = sprite_baseline("?", HOOK_MARK_SIZE, _HOOK_MARK_PAD)
BIG_MARK_CY = BIG_Y - HOOK_BIG.height / 2 + BIG_BASELINE - (_HOOK_MARK_BASELINE - HOOK_MARK.height / 2)   # same baseline
HOOK_CHIPS = [pill_sprite(txt, 60, WHITE, col + (255,), None, pad_x=34, pad_y=12)
              for txt, col in zip(("বুস্ট", "পোস্ট", "অ্যাড"), ((35, 116, 225), (124, 77, 255), (255, 122, 103)))]
HOOK_CHIP_X = (270, 500, 730)
HOOK_CHIP_Y = 1440
HOOK_CHIP_T = (1.00, 1.20, 1.40)
Q_SIZE, Q_Y, Q_CX, Q_GAP = 132, 1246, 510, 32
Q_WORDS = ("তুমি", "কী", "করবে")
_q_masks = [shaped_mask(w, Q_SIZE, "bold") for w in Q_WORDS]
_q_sprites = [text_sprite(w, Q_SIZE, WHITE, "bold")[0] for w in Q_WORDS]
_Q_WORD_BASELINE = sprite_baseline(Q_WORDS[0], Q_SIZE, text_sprite(Q_WORDS[0], Q_SIZE, WHITE, "bold")[1])
_q_b = [ink_bounds(m) for m in _q_masks]
_q_h = _q_masks[0].height
Q_MARK_SIZE = 200
Q_MARK, _Q_MARK_PAD = text_sprite("?", Q_MARK_SIZE, LIME, "bold")
_qm_mask = shaped_mask("?", Q_MARK_SIZE, "bold")
_qm0, _qm1 = ink_bounds(_qm_mask)
Q_INK_W = (sum(b - a for a, b in _q_b)
           + sum((_q_masks[i].width - _q_b[i][1]) + Q_GAP + _q_b[i + 1][0] for i in range(2))
           + MARK_GAP + (_qm1 - _qm0))
Q_X0 = Q_CX - Q_INK_W / 2                            # left edge of the ink of "তুমি"
Q_MASK_X0 = Q_X0 - _q_b[0][0]                        # left edge of the first word's mask
Q_WORD_CX = [Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:i]) + _q_masks[i].width / 2 for i in range(3)]
_q_last_left = Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:2])
Q_MARK_CX = mark_cx(_q_last_left + _q_b[2][1], Q_MARK, _Q_MARK_PAD, _qm_mask, MARK_GAP)
_Q_MARK_BASELINE = sprite_baseline("?", Q_MARK_SIZE, _Q_MARK_PAD)
Q_MARK_CY = Q_Y + _Q_WORD_BASELINE - (_Q_MARK_BASELINE - Q_MARK.height / 2)   # same baseline as the words
# The voice says "ডিজিটাল মার্কেটিংয়ে" 0.1-1.2 s, "১০০ টাকা?" 1.3-2.0 s, "তুমি কী করবে?" 2.2-2.9 s:
# each line pulses when it is spoken.
HOOK_SETTLE = 0.42                 # the note has tilted into place by now ...
LAND_PULSE_T = 0.20                # ... and "১০০ টাকা?" swells with it, so card and text move as one
BIG_PULSE_T, Q_PULSE_T = 1.30, 2.14


def bump(t, t0, dur=0.36, amp=0.09):
    """Scale factor 1 -> 1 + amp -> 1 between t0 and t0 + dur."""
    k = (t - t0) / dur
    return amp * math.sin(math.pi * k) if 0 < k < 1 else 0.0


def hook_note_pose(t):
    """The note tilts into place once (no spin, no trail, no shake) and then floats."""
    k = clamp01(t / HOOK_SETTLE)
    e = 1 - (1 - k) ** 3
    sc = 0.74 + 0.26 * e
    rot = -32 * (1 - e) - 6
    cy = 514 + 36 * (1 - e)
    if t > HOOK_SETTLE:
        u = t - HOOK_SETTLE
        cy += 9 * math.sin(math.tau * u / 1.9)
        rot += 2.5 * math.sin(math.tau * u / 2.6)
    return 540, cy, sc, rot


def scene_hook(t):
    """“ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? তুমি কী করবে?” - the whole question is on the first frame,
    the note settles into place with the "১০০ টাকা?" line, and the three options pop up."""
    img = background(t, "dots")
    fx, fd = new_layer()
    for x0, y0, speed, phase, size, col in SPARKLES:
        y = (y0 - speed * t) % H
        a = 0.16 + 0.12 * math.sin(t * 4 + phase)
        r = size * (0.8 + 0.3 * math.sin(t * 5 + phase))
        fd.ellipse((x0 - r, y - r, x0 + r, y + r), fill=col + (int(255 * max(0.0, a)),))
    img.alpha_composite(fx)

    cx, cy, sc, rot = hook_note_pose(t)
    put(img, rotated(scaled(HOOK_NOTE, sc), rot), cx, cy)

    # All three lines are fully visible from the very first frame (it is also the cover frame).
    put(img, HOOK_L1, W / 2, L1_Y)
    b = 1 + bump(t, LAND_PULSE_T, dur=0.44, amp=0.06) + bump(t, BIG_PULSE_T)
    put(img, scaled(HOOK_BIG, b), BIG_CX, BIG_Y)
    put(img, rotated(HOOK_MARK, 3 * math.sin(math.tau * t / 1.3)), BIG_MARK_CX, BIG_MARK_CY)
    q = 1 + bump(t, Q_PULSE_T, amp=0.07)
    for cx, sprite in zip(Q_WORD_CX, _q_sprites):
        put(img, scaled(sprite, q), cx, Q_Y + _q_h / 2)
    put(img, rotated(Q_MARK, 4 * math.sin(math.tau * t / 1.1 + 1.0)), Q_MARK_CX, Q_MARK_CY)

    for i, chip in enumerate(HOOK_CHIPS):
        k = pop(clamp01((t - HOOK_CHIP_T[i]) / 0.26))
        if k <= 0:
            continue
        put(img, scaled(chip, k), HOOK_CHIP_X[i], HOOK_CHIP_Y + 5 * math.sin(math.tau * t / 1.4 - i * 0.9))
    return img


# ----------------------------------------------------------------------------- spend (2.9-5.2 s)
BTN_Y = 380
POCKET_Y = 880
SAVE_Y = 800                       # top of the "সঞ্চয়" line, above the pocket
CROSS_T = 0.70                     # the voice says "এখনই খরচ করতাম না" from here on (the line starts 0.20 s into the scene)
CROSS_DUR = 0.30
DROP_T, DROP_END = 1.00, 1.55      # the note goes into the pocket while that is said ...
SAVED_T = 1.60                     # ... and is saved
CROSS_OUT_T, CROSS_OUT_DUR = 1.15, 0.25   # the cross fades out while the note is going into the pocket


def scene_spend(t):
    """“আমি হলে এখনই খরচ করতাম না।” - the boost button is crossed out, the note goes into the pocket."""
    img = background(t, "dots")
    fx, fd = new_layer()
    px, py = (W - POCKET_BACK.width) // 2, POCKET_Y
    img.alpha_composite(POCKET_BACK, (px, py))
    p = smooth((t - DROP_T) / (DROP_END - DROP_T))
    bob = 6 * math.sin(math.tau * t / 0.8) * (1 - p)   # the note floats until it drops ...
    if t > DROP_END:
        bob = 5 * math.sin(math.tau * (t - DROP_END) / 0.9)   # ... and bobs in the pocket
    ny = 720 + (py + 105 - 720) * p + bob          # ends inside the pocket, behind its front panel
    note = make_note(1.5 - 0.4 * p)
    img.alpha_composite(note, (int(W / 2 - note.width / 2), int(ny - note.height / 2)))
    img.alpha_composite(POCKET_FRONT, (px, py))

    crossed = t >= CROSS_T + CROSS_DUR
    gone = smooth((t - CROSS_OUT_T) / CROSS_OUT_DUR)
    put(img, scaled(BOOST if not crossed else BOOST_OFF, 0.55 + 0.45 * pop(clamp01(t / 0.24))), W / 2, BTN_Y)
    c1 = smooth((t - CROSS_T) / 0.17)
    c2 = smooth((t - CROSS_T - 0.17) / 0.18)
    x0, y0, x1, y1 = W // 2 - 200, BTN_Y - 78, W // 2 + 200, BTN_Y + 78
    if c1 > 0 and not crossed:
        d = ImageDraw.Draw(img)
        d.line((x0, y0, x0 + (x1 - x0) * c1, y0 + (y1 - y0) * c1), fill=CORAL + (255,), width=26)
        if c2 > 0:
            d.line((x1, y0, x1 + (x0 - x1) * c2, y0 + (y1 - y0) * c2), fill=CORAL + (255,), width=26)
    elif crossed and gone < 1:
        tc = CROSS_T + CROSS_DUR
        put(img, scaled(CROSS, 1 + 0.06 * math.sin(math.tau * (t - tc) / 0.8)), W / 2, BTN_Y, 1 - gone)
        tr = ((t - tc) % 0.9) / 0.9               # "no" signal keeps pulsing out of the button
        e = 70 * tr
        fd.rounded_rectangle((x0 - e, y0 - e, x1 + e, y1 + e), radius=40 + e,
                             outline=CORAL + (int(190 * (1 - tr) * (1 - gone)),), width=6)
    a = smooth((t - 0.35) / 0.2) * (1 - smooth((t - DROP_T) / 0.2))
    if a > 0:                                       # an arrow shows where the note goes
        ay = 520 + 10 * math.sin(math.tau * t / 0.5)
        fd.line((W // 2, ay, W // 2, ay + 44), fill=LIME + (int(255 * a),), width=14)
        fd.polygon(((W // 2 - 30, ay + 40), (W // 2 + 30, ay + 40), (W // 2, ay + 78)), fill=LIME + (int(255 * a),))
    if t > SAVED_T:                                 # ... and it is saved
        s = min(pop((t - SAVED_T) / 0.3), 1.15)
        cx, cy, r = 480, SAVE_Y + 24, 26 * s
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
        fd.line([(cx - 11 * s, cy + 1 * s), (cx - 3 * s, cy + 10 * s), (cx + 13 * s, cy - 9 * s)],
                fill=BG + (255,), width=max(3, int(6 * s)), joint="curve")
        draw_text(img, "সঞ্চয়", 575, SAVE_Y, 46, LIME, 300, "bold")
    if t > SAVED_T - 0.1:                           # the saved note twinkles
        for i, (sx, sy) in enumerate(((262, 918), (818, 918), (300, 1010), (780, 1010))):
            k = abs(math.sin(math.tau * (t - (SAVED_T - 0.1)) / 0.9 + i * 1.1))
            r = 18 * k
            if r > 2:
                fd.polygon(star_points(sx, sy, r), fill=LIME + (int(255 * min(1.0, k + 0.2)),))
    img.alpha_composite(fx)
    return img


# ----------------------------------------------------------------------------- screen (5.2-10.9 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PROMPT_CROP = SCREEN_DIR / "chat_prompt.png"              # the user's own screenshot (crop_screen.py)
PRODUCT_REAL = SCREEN_DIR / "product_real.jpg"            # the shop's own product photo, when it is added
PRODUCT_EXAMPLE = SCREEN_DIR / "product_example.jpg"      # AI-generated example photo (labelled on screen)
CARD_X, CARD_W = 40, 1000                                 # the chat card
CARD_CY = 670                                             # ... centred on this line; it grows around it
CHAT_BG = (33, 33, 33)
COMPOSER_BG = (27, 27, 27)
POST_BG = (21, 21, 23)
POST_EDGE = (72, 72, 78)
CARD_COL = (CYAN, LIME, CORAL)
SEND_BTN_BOX = (728, 165, 768, 205)                       # the blue send button inside chat_prompt.png
SEND_BTN_SIZE = 56
# The prompt as the user typed it; the square brackets around the product, the price and the shop are
# left out, as in the last cuts. The first line is the one that stays on screen.
PROMPT_KEY = "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।"
PROMPT_LINES = ("পণ্য: handbag, দাম: 100 টাকা,",
                "দোকান: Rohan bag house,",
                "ঠিকানা: Muktagacha Mymensingh",
                "প্রতিটি পোস্ট ২-৩ লাইনের হবে।",
                "সত্যিকারের ছাড় না থাকলে “বিশেষ অফার”",
                "বা ছাড়ের কথা লিখবে না।")
PAD = 26                                                  # inner padding of the card
KEY_SIZE = 40
COMPOSER_SIZE, COMPOSER_PITCH = 42, 64
COMPOSER_X, COMPOSER_W = 30, 940
KEY_Y = PAD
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
POST_X, POST_W = 30, 940                                  # the post cards, inside the chat card
PHOTO_W, PHOTO_H = POST_W - 32, 360                       # the product photo on top of post 1
PHOTO_LABEL = ("উদাহরণ ছবি", "আসল পণ্য নয়")         # the note on the example photo
HERO_SIZE = (54, 48, 40)                                  # headline, price line, shop line of post 1
PREVIEW_SIZE = (36, 32)                                   # headline, price line of the previews
HERO_H = 16 + PHOTO_H + 14 + sum(int(s * 1.35) + 2 for s in HERO_SIZE) + 16
PREVIEW_H = 12 + sum(int(s * 1.35) + 2 for s in PREVIEW_SIZE) + 12
SEND_T = 0.50                                             # the send button is tapped
GROW_T = 0.63                                             # the composer folds away ...
FOLD_DUR = 0.30
HERO_T = 1.12                                             # ... post 1 arrives, large, with the product photo
MORE_T = 1.62                                             # "আরও ২টি পোস্ট তৈরি হয়েছে।"
PREVIEW_T = (1.77, 2.07)                                  # posts 2 and 3 arrive as previews
READ_T = (4.40, 4.80, 5.20)                               # in the reading beat after the line each one is outlined in turn
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 36, CYAN, (14, 30, 46, 245), (46, 77, 91))
MORE_LABEL = pill_sprite("আরও ২টি পোস্ট তৈরি হয়েছে।", 30, SOFT, (14, 30, 46, 255), (46, 77, 91),
                         pad_y=5, weight="semibold")


def make_key_line():
    """The first line of the prompt: the one line that stays on screen for the whole scene."""
    mask, (left, top, right, bottom) = ink_text(PROMPT_KEY, KEY_SIZE, "bold")
    w, h = right - left + 44, bottom - top + 22
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, w - 1, h - 1), radius=18, fill=(18, 18, 18, 255),
                                        outline=LIME + (255,), width=3)
    s.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (22 - left, 11 - top), mask)
    return s


KEY_LINE = make_key_line()
HERO_Y = KEY_Y + KEY_LINE.height + 22
MORE_Y = HERO_Y + HERO_H + 14
PREVIEW_Y = MORE_Y + MORE_LABEL.height + 14
COMPOSER_H = PAD + (len(PROMPT_LINES) - 1) * COMPOSER_PITCH + int(COMPOSER_SIZE * 1.35) + PAD
# The card is only as tall as what is in it: the prompt, then post 1, then the two previews.
CARD_H = (KEY_Y + KEY_LINE.height + 30 + COMPOSER_H + PAD,
          HERO_Y + HERO_H + 22,
          MORE_Y + MORE_LABEL.height + 14 + 22,
          PREVIEW_Y + PREVIEW_H + 22,
          PREVIEW_Y + 2 * PREVIEW_H + 12 + 22)
CARD_GROW = ((HERO_T - 0.17, 0, 1), (MORE_T - 0.12, 1, 2), (PREVIEW_T[0] - 0.07, 2, 3), (PREVIEW_T[1] - 0.07, 3, 4))


def card_height(t):
    h = float(CARD_H[0])
    for t0, a, b in CARD_GROW:
        h += (CARD_H[b] - CARD_H[a]) * smooth((t - t0) / 0.34)
    return round(h)


def make_send_button():
    """The blue send button of the chat (drawn; the screenshot's own button is used when it is there)."""
    n = SEND_BTN_SIZE
    s = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.ellipse((0, 0, n - 1, n - 1), fill=(0, 120, 255, 255))
    d.line((n / 2, n * 0.70, n / 2, n * 0.30), fill=WHITE + (255,), width=4)
    d.line((n * 0.32, n * 0.46, n / 2, n * 0.30, n * 0.68, n * 0.46), fill=WHITE + (255,), width=4, joint="curve")
    return s


def make_composer(send):
    """The rest of the prompt in the composer box, with the send button."""
    s = Image.new("RGBA", (COMPOSER_W, COMPOSER_H), COMPOSER_BG + (255,))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, COMPOSER_W - 1, COMPOSER_H - 1), radius=26,
                                        outline=(78, 78, 78, 255), width=2)
    for i, line in enumerate(PROMPT_LINES):
        draw_text_left(s, line, 34, PAD + i * COMPOSER_PITCH, COMPOSER_SIZE, (236, 236, 236),
                       COMPOSER_W - 68, "semibold")
    s.alpha_composite(send, (COMPOSER_W - send.width - 26, COMPOSER_H - send.height - 22))
    return s


def load_product():
    """The product photo of the posts: the shop's own photo when it is there, else the example photo."""
    if PRODUCT_REAL.exists():
        return Image.open(PRODUCT_REAL).convert("RGB"), True
    if PRODUCT_EXAMPLE.exists():
        return Image.open(PRODUCT_EXAMPLE).convert("RGB"), False
    return None, False


def photo_placeholder(w, h, text):
    s = Image.new("RGBA", (w, h), (58, 58, 62, 255))
    draw_text(s, text, w / 2, (h - 40) / 2, 30, SOFT, w - 20, "semibold")
    return rounded_image(s, 14)


def hero_photo(product, real):
    """The photo of post 1: the handbag with room under it for the example label."""
    if product is None:
        return photo_placeholder(PHOTO_W, PHOTO_H, "পণ্যের ছবি এখানে বসবে")
    if real:                                        # the shop's own photo: fill the frame, keep its proportions
        return rounded_image(ImageOps.fit(product, (PHOTO_W, PHOTO_H), Image.LANCZOS).convert("RGBA"), 14)
    w, h = product.size                             # the example photo: the bag fills the height
    box = (round(0.0865 * w), round(0.2747 * h), round(0.9135 * w), round(0.8620 * h))   # 1138 x 451 of 1376 x 768
    return rounded_image(product.crop(box).resize((PHOTO_W, PHOTO_H), Image.LANCZOS).convert("RGBA"), 14)


def make_photo_label():
    """The note on the example photo: two short lines in a dark box, in the top right corner."""
    boxes = [ink_text(line, 28, "semibold") for line in PHOTO_LABEL]
    w = max(r - l for _, (l, _, r, _) in boxes) + 28
    h = sum(b - t for _, (_, t, _, b) in boxes) + 8 + 20
    s = Image.new("RGBA", (w, h), (0, 0, 0, 200))
    y = 10
    for mask, (left, top, right, bottom) in boxes:
        s.paste(Image.new("RGBA", mask.size, WHITE + (255,)), (14 - left, y - top), mask)
        y += bottom - top + 8
    return rounded_image(s, 10)


PHOTO_LABEL_SPRITE = make_photo_label()


def make_hero(product, real):
    """Post 1, large: the product photo, then the question, the price and the shop with its address."""
    tag, head, price, addr = POSTS[0]
    s = Image.new("RGBA", (POST_W, HERO_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, POST_W - 1, HERO_H - 1), radius=24, fill=POST_BG + (255,),
                                        outline=POST_EDGE + (255,), width=2)
    s.alpha_composite(hero_photo(product, real), (16, 16))
    s.alpha_composite(pill_sprite(tag, 30, CARD_COL[0], (10, 12, 16, 240), None, pad_x=18, pad_y=5), (28, 28))
    if not real:                                    # the example photo says so, on the photo itself
        s.alpha_composite(PHOTO_LABEL_SPRITE, (16 + PHOTO_W - PHOTO_LABEL_SPRITE.width - 12, 16 + 12))
    y = 16 + PHOTO_H + 14
    for text, size, col, weight in zip((head, price, addr), HERO_SIZE, (WHITE, LIME, SOFT), ("bold", "bold", "semibold")):
        draw_text_left(s, text, 36, y, size, col, POST_W - 72, weight)
        y += int(size * 1.35) + 2
    return s


def make_preview(i):
    """Post 2 or 3 as a preview: its headline, then its tag in front of its price line."""
    tag, head, price, _addr = POSTS[i]
    s = Image.new("RGBA", (POST_W, PREVIEW_H), (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, POST_W - 1, PREVIEW_H - 1), radius=20, fill=POST_BG + (255,),
                                        outline=POST_EDGE + (255,), width=2)
    draw_text_left(s, head, 30, 12, PREVIEW_SIZE[0], WHITE, POST_W - 54, "bold")
    y = 12 + int(PREVIEW_SIZE[0] * 1.35) + 2
    tag_sprite = pill_sprite(tag, 26, CARD_COL[i], (10, 12, 16, 240), None, pad_x=14, pad_y=4)
    s.alpha_composite(tag_sprite, (30, y + (int(PREVIEW_SIZE[1] * 1.35) - tag_sprite.height) // 2))
    x = 30 + tag_sprite.width + 14
    draw_text_left(s, price, x, y, PREVIEW_SIZE[1], LIME, POST_W - x - 24, "semibold")
    return s


def load_screen():
    """The composer (prompt + send button) and the product photo for the posts."""
    if PROMPT_CROP.exists():
        prompt = Image.open(PROMPT_CROP).convert("RGB")
        send = prompt.crop(SEND_BTN_BOX).resize((SEND_BTN_SIZE, SEND_BTN_SIZE), Image.LANCZOS)
        send = rounded_image(send.convert("RGBA"), SEND_BTN_SIZE // 2)
    else:
        send = make_send_button()
    product, real = load_product()
    return make_composer(send), product, real


def screen_placeholder(t):
    """Used only when the screenshot is missing."""
    img = background(t, "plain")
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((110, 400, 970, 1180), radius=40, fill=(11, 23, 38, 255), outline=CYAN + (255,), width=4)
    r = 6 + int(4 * abs(math.sin(t * 3)))
    d.rounded_rectangle((465 - r, 470 - r, 615 + r, 730 + r), radius=24, outline=WHITE + (255,), width=6)
    d.line((520, 500, 560, 500), fill=WHITE + (255,), width=6)
    d.ellipse((530, 690, 550, 710), fill=WHITE + (255,))
    draw_text(img, "স্ক্রিন রেকর্ডিং এখানে বসবে", W // 2, 790, 56, WHITE, 780, "bold")
    draw_text(img, "AI চ্যাট: প্রম্পট + ৩টি পোস্ট", W // 2, 890, 44, MUTED, 780, "semibold")
    draw_text(img, "৫.৭ সেকেন্ড", W // 2, 990, 50, CYAN, 780, "bold")
    return img


_POST_SPRITES = {}


def scene_screen(t, shots):
    """“AI দিয়ে দোকানের জন্য তিনটি পোস্ট বিনা খরচে তৈরি করতাম।” - the prompt is shown and sent, then the
    AI's three posts arrive: the first one large, with the product photo, the other two as previews.
    The chat card is only as tall as its content and stays centred."""
    if shots is None:
        return screen_placeholder(t)
    composer, product, real = shots
    ch = card_height(t)
    y0 = CARD_CY - ch // 2
    img = background(t, "plain")
    card = Image.new("RGBA", (CARD_W, ch), CHAT_BG + (255,))
    cd = ImageDraw.Draw(card)

    k = smooth((t - GROW_T) / FOLD_DUR)               # the prompt is sent: the composer folds away
    if k < 1:
        comp(card, faded(composer, 1 - k), COMPOSER_X, KEY_Y + KEY_LINE.height + 30)

    c = ease_out((t - 0.10) / 0.3)                    # the key line stays, large, for the whole scene
    lx = (CARD_W - KEY_LINE.width) / 2
    ly = KEY_Y + 18 * (1 - c)
    if c > 0:
        comp(card, faded(KEY_LINE, c), lx, ly)
        if k < 1:                                     # ... with a pointer to the composer while it is there
            tip = lx + 150
            cd.polygon(((tip - 16, ly + KEY_LINE.height - 2), (tip + 16, ly + KEY_LINE.height - 2),
                        (tip, ly + KEY_LINE.height + 14)), fill=LIME + (int(255 * c * (1 - k)),))

    if id(shots) not in _POST_SPRITES:
        _POST_SPRITES[id(shots)] = (make_hero(product, real), make_preview(1), make_preview(2))
    posts = _POST_SPRITES[id(shots)]
    for i, tp in enumerate((HERO_T,) + PREVIEW_T):    # the three posts arrive one by one
        p = ease_out((t - tp) / 0.36)
        if p <= 0:
            continue
        py = (HERO_Y, PREVIEW_Y, PREVIEW_Y + PREVIEW_H + 12)[i]
        px = POST_X + 120 * (1 - p)
        comp(card, faded(posts[i], p), px, py)
        hot = 1 - smooth((t - tp - 0.5) / 0.4)        # the newest post is outlined for a moment
        read = clamp01(1 - abs(t - (READ_T[i] + 0.2)) / 0.22)   # ... and each post again in the reading beat
        glow = max(hot, read)
        if glow > 0:
            cd.rounded_rectangle((px - 4, py - 4, px + POST_W + 3, py + posts[i].height + 3), radius=28,
                                 outline=CARD_COL[i] + (int(255 * glow * p),), width=6)

    p = ease_out((t - MORE_T) / 0.3)                  # the line between post 1 and the two previews
    if p > 0:
        comp(card, faded(MORE_LABEL, p), (CARD_W - MORE_LABEL.width) / 2, MORE_Y + 8 * (1 - p))

    mask = Image.new("L", (CARD_W, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CARD_W - 1, ch - 1), radius=34, fill=255)
    card.putalpha(ImageChops.multiply(card.getchannel("A"), mask))
    img.alpha_composite(card, (CARD_X, y0))

    tr = (t - SEND_T) / 0.4                           # tap on the send button
    if 0 < tr < 1:
        fx, fd = new_layer()
        cx = CARD_X + COMPOSER_X + COMPOSER_W - 26 - SEND_BTN_SIZE / 2
        cy = y0 + KEY_Y + KEY_LINE.height + 30 + COMPOSER_H - 22 - SEND_BTN_SIZE / 2
        r = 40 + 70 * tr
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
        img.alpha_composite(fx)

    ImageDraw.Draw(img).rounded_rectangle((CARD_X, y0, CARD_X + CARD_W - 1, y0 + ch - 1), radius=34,
                                          outline=CYAN + (255,), width=4)
    img.alpha_composite(SCREEN_CHIP, (CARD_X + CARD_W - SCREEN_CHIP.width - 36, y0 - SCREEN_CHIP.height // 2))
    return img


_SCREEN_LAST = {}


def screen_last_frame(shots):
    """The last frame of the screen scene; the boost scene dissolves out of it."""
    if id(shots) not in _SCREEN_LAST:
        _SCREEN_LAST[id(shots)] = scene_screen(SCENES[2][1] - 1 / FPS, shots)
    return _SCREEN_LAST[id(shots)]


# ----------------------------------------------------------------------------- boost (10.9-17.7 s)
DISSOLVE_T = 0.24                      # the posts of the last scene dissolve into this chart
# Sample numbers, not a real result: how many people wrote to the shop and how many ordered, per post.
# Post 2 shows that many messages do not mean many orders.
RESP = ((10, 5), (8, 1), (3, 0))
INBOX_ALPHA = 150                      # the inbox bars are the lighter series, the orders the bright one
PLOT_L, PLOT_R = 90, 990
BASE_Y = 742                           # the bars stand on this line
BAR_MAX_H = 380                         # the tallest bar (10 messages)
GROUP_CX = (240, 540, 840)
BAR_W, BAR_GAP = 88, 14
# Line 4 starts 0.57 s before the scene: "যে পোস্টে বেশি অর্ডার আসে" ends at 1.22 s, "এবং প্রাথমিক
# হিসাবেও লাভের সুযোগ থাকে" runs 1.42-3.60 s, "১০০ টাকা শুধু সেটিতেই বুস্ট করতাম" 3.80-5.84 s.
# The scene is read in three steps, one after the other (tenth review).
GROUP_T = (0.25, 0.45, 0.65)           # step 1: the results of the three posts grow
SELECT_T = 1.00                        # step 2: post 1 is picked, it has the most orders
LEDGER_T = 1.60                        # step 3: the sample calculation for that post
TERM_T = (1.85, 2.20, 2.55, 2.90)      # ... its four terms, one by one
WARN_T = 3.25                          # ... and what this example does not count
BUDGET_T = 3.85                        # the 100-taka term is underlined as the voice says "১০০ টাকা"
STEP_LABELS = ("১ · তিনটি পোস্টের ফলাফল", "২ · সবচেয়ে বেশি অর্ডার", "৩ · ১০০ টাকা বুস্টের হিসাব")
STEP_T = (0.0, SELECT_T, LEDGER_T)     # only the current step is on screen
STEP_Y = 152
EXAMPLE_TAG = pill_sprite("উদাহরণ · নমুনা সংখ্যা", 28, SOFT, (14, 30, 46, 235), (46, 77, 91), pad_y=6,
                          weight="semibold")
LEDGER_Y = 852
LEDGER_COL_X = (165, 395, 625, 855)    # centres of the four terms
WARN_FG, WARN_BG, WARN_EDGE = (255, 221, 115), (54, 38, 8, 245), (255, 190, 70)


def bn(n):
    """A number in Bengali digits."""
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


# The sample calculation for post 1: the orders it had before any boost, at 100 taka each, 50 taka
# paid for each bag, and the 100 taka that is still to be spent on the boost. It is not a result of
# the boost, and what is left is not called profit: packaging, delivery and other costs are not
# part of this example, and their real amounts are not known. The first number is what the
# confirmed orders would bring in if they all go through (an order can still be cancelled), so it
# is the potential value of the orders, not sales.
_ORDERS = RESP[0][1]
_SALES, _COST, _AD = _ORDERS * 100, _ORDERS * 50, 100
LEDGER_TERMS = ((bn(_SALES), f"{bn(_ORDERS)}টি অর্ডার × {bn(100)}", WHITE),
                (bn(_COST), f"{bn(_ORDERS)}টি ব্যাগ × {bn(50)}", WHITE),
                (bn(_AD), "বিজ্ঞাপন বাজেট", CYAN),
                (bn(_SALES - _COST - _AD), "অবশিষ্ট", LIME))
LEDGER_SIGNS = ("−", "−", "=")
LEDGER_TITLE = text_sprite("নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ", 32, CYAN, "bold", shadow=False)[0]
TERM_SPRITES = [(text_sprite(num, 80, col, "bold", shadow=False)[0],
                 text_sprite(label, 30, MUTED, "semibold", shadow=False)[0]) for num, label, col in LEDGER_TERMS]
SIGN_SPRITES = [text_sprite(s, 56, MUTED, "bold", shadow=False)[0] for s in LEDGER_SIGNS]
GROUP_LABELS = [text_sprite(f"পোস্ট {bn(i + 1)}", 40, WHITE, "bold", shadow=False)[0] for i in range(3)]


def make_step_chip(label, with_note=False):
    """The chip that names the current step; the third one carries the 100-taka note."""
    mask, (left, top, right, bottom) = ink_text(label, 36, "bold")
    h = 72
    icon_w = 88 if with_note else 0
    w = right - left + icon_w + 56
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=LIME + (255,))
    x = 28
    if with_note:
        nw, nh = 76, 44
        ny = (h - nh) // 2
        d.rounded_rectangle((x, ny, x + nw, ny + nh), radius=9, fill=(22, 44, 58, 255), outline=BG + (255,), width=3)
        m, (ml, mt, mr, mb) = ink_text("১০০", 26, "bold")
        s.paste(Image.new("RGBA", m.size, LIME + (255,)),
                (x + (nw - (mr - ml)) // 2 - ml, ny + (nh - (mb - mt)) // 2 - mt), m)
        x += nw + 12
    s.paste(Image.new("RGBA", mask.size, BG + (255,)), (x - left, (h - (bottom - top)) // 2 - top), mask)
    return s


def make_selected_label():
    """“✓ পোস্ট ১” in lime: the post that is picked."""
    mask, (left, top, right, bottom) = ink_text("পোস্ট ১", 40, "bold")
    r = 22
    w, h = 2 * r + 12 + right - left, max(2 * r, bottom - top)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    cx, cy = r, h / 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
    d.line([(cx - 10, cy + 1), (cx - 3, cy + 9), (cx + 11, cy - 8)], fill=BG + (255,), width=6, joint="curve")
    s.paste(Image.new("RGBA", mask.size, LIME + (255,)), (2 * r + 12 - left, (h - (bottom - top)) // 2 - top), mask)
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


def make_warning(text, size=34):
    """The line under the calculation that says what this example does not count: a bright pill with a warning sign."""
    mask, (left, top, right, bottom) = ink_text(text, size, "bold")
    pad_x, pad_y, icon_w, gap = 24, 13, 32, 14
    w, h = right - left + icon_w + gap + pad_x * 2, bottom - top + pad_y * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=WARN_BG, outline=WARN_EDGE + (255,), width=3)
    x0, x1, y0, y1 = pad_x, pad_x + icon_w, h // 2 - 15, h // 2 + 15       # the triangle and its "!"
    cx = (x0 + x1) / 2
    d.polygon(((x0, y1), (cx, y0), (x1, y1)), fill=WARN_FG + (255,))
    d.line((cx, y0 + 11, cx, y0 + 19), fill=WARN_BG[:3] + (255,), width=4)
    d.ellipse((cx - 2.5, y1 - 8, cx + 2.5, y1 - 3), fill=WARN_BG[:3] + (255,))
    s.paste(Image.new("RGBA", mask.size, WARN_FG + (255,)), (pad_x + icon_w + gap - left, pad_y - top), mask)
    return s


STEP_CHIPS = [make_step_chip(label, with_note=(i == 2)) for i, label in enumerate(STEP_LABELS)]
SELECTED_LABEL = make_selected_label()
LEGEND = make_legend()
LEDGER_NOTE = make_warning("অর্ডার বাতিল হতে পারে · প্যাকেজিং ও ডেলিভারি খরচ বাদ")
LEDGER_NOTE_Y = LEDGER_Y + 252               # top edge of the warning, under the calculation


def group_layer(i, grow, label_alpha=1.0):
    """Post i of the chart: its two bars, their numbers and its label, on a transparent layer."""
    layer, d = new_layer()
    cx = GROUP_CX[i]
    inbox, orders = RESP[i]
    series = ((cx - BAR_GAP / 2 - BAR_W, inbox, CYAN, INBOX_ALPHA, 38, "semibold"),
              (cx + BAR_GAP / 2, orders, LIME, 255, 62, "bold"))
    for x, val, col, a, size, weight in series:
        h = BAR_MAX_H * val / 10 * grow
        if h >= 2:
            d.rounded_rectangle((x, BASE_Y - h, x + BAR_W - 1, BASE_Y - 1), radius=min(10, h / 2), fill=col + (a,))
        num = text_sprite(bn(val), size, col if val else MUTED, weight, shadow=False)[0]
        put(layer, num, x + BAR_W / 2, BASE_Y - h - 6 - num.height / 2, clamp01(grow * 1.6))
    put(layer, GROUP_LABELS[i], cx, BASE_Y + 14 + GROUP_LABELS[i].height / 2, label_alpha)
    return layer


def scene_boost(t, shots):
    """“যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেটিতেই বুস্ট করতাম।”
    - step 1: the three posts with their results (sample numbers); step 2: the one with the most
    orders is picked; step 3: a sample calculation shows what is left before the costs that are not
    counted, with the 100 taka as the ad budget."""
    img = background(t, "plain")
    fx, fd = new_layer()

    cur = max(i for i in range(3) if t >= STEP_T[i])          # the chip names the current step
    a = smooth((t - STEP_T[cur]) / 0.22)
    chip = STEP_CHIPS[cur]
    put(img, chip, 70 + chip.width / 2, STEP_Y + 10 * (1 - a), a)
    if cur > 0 and a < 1:
        prev = STEP_CHIPS[cur - 1]
        put(img, prev, 70 + prev.width / 2, STEP_Y, 1 - a)
    put(img, EXAMPLE_TAG, 1010 - EXAMPLE_TAG.width / 2, STEP_Y, smooth(t / 0.3))

    fd.line((PLOT_L, BASE_Y, PLOT_R, BASE_Y), fill=(70, 96, 118, 255), width=3)          # the axis
    for val in (5, 10):                                                                   # two grid lines
        y = BASE_Y - BAR_MAX_H * val / 10
        fd.line((PLOT_L, y, PLOT_R, y), fill=(28, 46, 64, 255), width=2)
    img.alpha_composite(fx)

    sel = smooth((t - SELECT_T) / 0.3)                      # step 2: the other two posts step back
    for i in range(3):
        grow = ease_out((t - GROUP_T[i]) / 0.42)
        if grow <= 0:
            continue
        put(img, group_layer(i, grow, 1 - sel if i == 0 else 1.0), W / 2, H / 2, 1 - 0.72 * sel if i else 1.0)
    put(img, LEGEND, PLOT_R - LEGEND.width / 2, 300, smooth((t - 0.3) / 0.3))
    if sel > 0:
        y = BASE_Y + 14 + GROUP_LABELS[0].height
        put(img, SELECTED_LABEL, GROUP_CX[0], y - SELECTED_LABEL.height / 2, sel)
        fx, fd = new_layer()
        fd.line((GROUP_CX[0] - 105, y + 6, GROUP_CX[0] + 105, y + 6), fill=LIME + (int(255 * sel),), width=6)
        click = (t - SELECT_T) / 0.45               # a tap on post 1: a ring that grows out of its bars
        if click < 1:
            e = 8 + 34 * ease_out(click)
            fd.rounded_rectangle((GROUP_CX[0] - 112 - e, BASE_Y - BAR_MAX_H - 46 - e, GROUP_CX[0] + 112 + e, BASE_Y + 5),
                                 radius=24 + e, outline=LIME + (int(230 * (1 - click)),), width=6)
        img.alpha_composite(fx)

    la = smooth((t - LEDGER_T) / 0.3)                       # step 3: the sample calculation
    if la > 0:
        fx, fd = new_layer()
        fd.line((70, LEDGER_Y, 1010, LEDGER_Y), fill=(46, 77, 91, int(255 * la)), width=2)
        img.alpha_composite(fx)
        put(img, LEDGER_TITLE, 70 + LEDGER_TITLE.width / 2, LEDGER_Y + 16 + LEDGER_TITLE.height / 2 + 10 * (1 - la), la)
        for i, (num, label) in enumerate(TERM_SPRITES):
            if t <= TERM_T[i]:
                continue
            ta = smooth((t - TERM_T[i]) / 0.25)
            cx = LEDGER_COL_X[i]
            put(img, num, cx, LEDGER_Y + 110 + 14 * (1 - ta), ta)
            put(img, label, cx, LEDGER_Y + 186 + 14 * (1 - ta), ta)
            if i:                                           # the sign in front of this term
                put(img, SIGN_SPRITES[i - 1], (LEDGER_COL_X[i - 1] + cx) / 2, LEDGER_Y + 110 + 14 * (1 - ta), ta)
        na = smooth((t - WARN_T) / 0.3)                     # the costs that this example does not count
        if na > 0:
            put(img, LEDGER_NOTE, W / 2, LEDGER_NOTE_Y + LEDGER_NOTE.height / 2 + 10 * (1 - na), na)
        ba = smooth((t - BUDGET_T) / 0.3)                   # the 100 taka: the whole ad budget
        if ba > 0:
            fx, fd = new_layer()
            x0, x1 = LEDGER_COL_X[2] - 104, LEDGER_COL_X[2] + 104
            fd.line((x0, LEDGER_Y + 214, x0 + (x1 - x0) * ba, LEDGER_Y + 214), fill=CYAN + (255,), width=6)
            img.alpha_composite(fx)

    k = smooth(t / DISSOLVE_T)                              # ... out of the last frame of the screen scene
    if k < 1:
        put(img, screen_last_frame(shots), W / 2, H / 2, 1 - k)
    return img


# ----------------------------------------------------------------------------- ask (17.7-22.7 s)
ASK_L0 = text_sprite("ডিজিটাল মার্কেটিংয়ের জন্য", 66, SOFT, "semibold")[0]     # what the 100 taka is for
ASK_L1 = text_sprite("১০০ টাকা পেলে তুমি", 100, WHITE, "bold")[0]
ASK_Q, _ASK_Q_PAD = text_sprite("কী করতে", 210, LIME, "bold")
ASK_QY = 910                         # centre line of the big question
ASK_MARK_SIZE = 220
ASK_MARK, _ASK_MARK_PAD = text_sprite("?", ASK_MARK_SIZE, LIME, "bold")
_ASK_BASELINE = sprite_baseline("কী করতে", 210, _ASK_Q_PAD)
_ASK_MARK_BASELINE = sprite_baseline("?", ASK_MARK_SIZE, _ASK_MARK_PAD)
ASK_MARK_CY = ASK_QY - ASK_Q.height / 2 + _ASK_BASELINE - (_ASK_MARK_BASELINE - ASK_MARK.height / 2)
_aq_mask = shaped_mask("কী করতে", 210, "bold")
_aq0, _aq1 = ink_bounds(_aq_mask)
_am_mask = shaped_mask("?", ASK_MARK_SIZE, "bold")
_am0, _am1 = ink_bounds(_am_mask)
ASK_INK_W = (_aq1 - _aq0) + MARK_GAP + (_am1 - _am0)
ASK_QX = W / 2 - ASK_INK_W / 2 - _aq0             # left edge of the mask of "কী করতে"
ASK_MARK_CX = mark_cx(ASK_QX + _aq1, ASK_MARK, _ASK_MARK_PAD, _am_mask, MARK_GAP)
ASK_L0_Y, ASK_L1_Y, ASK_CTA_Y = 610, 722, 1150
# The voice (line 5, 4.38 s, starting 0.08 s into the scene) says "ডিজিটাল মার্কেটিংয়ের জন্য" 0.08-1.57 s,
# "১০০ টাকা পেলে তুমি" 1.72-2.84 s, "কী করতে?" 2.95-3.45 s and "কমেন্টে বলো" 3.92-4.46 s:
# each line arrives as it is spoken.
ASK_T = (0.05, 1.62, 2.82, 3.84)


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
    """“ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা পেলে তুমি কী করতে? কমেন্টে বলো।” - the closing question, spoken in
    full, with one call to action."""
    img = background(t, "glow")
    a0 = smooth((t - ASK_T[0]) / 0.3)
    paste_centered(img, ASK_L0, W / 2, ASK_L0_Y - ASK_L0.height / 2 + int((1 - a0) * 30), a0)
    a1 = smooth((t - ASK_T[1]) / 0.3)
    paste_centered(img, ASK_L1, W / 2, ASK_L1_Y - ASK_L1.height / 2 + int((1 - a1) * 36), a1)
    a2 = smooth((t - ASK_T[2]) / 0.3)
    put(img, ASK_Q, ASK_QX + _aq_mask.width / 2, ASK_QY + int((1 - a2) * 36), a2)
    if a2 > 0:
        put(img, rotated(ASK_MARK, 3 * math.sin(math.tau * t / 1.3)), ASK_MARK_CX, ASK_MARK_CY, a2)
    a3 = smooth((t - ASK_T[3]) / 0.3)
    if a3 > 0:
        pulse = 1 + 0.03 * math.sin(math.tau * (t - ASK_T[3] - 0.6) / 0.9) if t > ASK_T[3] + 0.6 else 1.0
        put(img, scaled(ASK_CTA, pulse), W / 2, ASK_CTA_Y + 20 * (1 - a3), a3)
    return img


# ----------------------------------------------------------------------------- assembly
def draw_caption(img, text):
    img = img.convert("RGBA")
    w, h = measure(text, CAPTION_SIZE, "semibold")
    x = (W - w) // 2
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((x - 30, CAPTION_Y - 22, x + w + 30, CAPTION_Y + h + 22), radius=30,
                        fill=(3, 10, 19, 232), outline=(59, 81, 99, 200), width=3)
    draw_text(img, text, W // 2, CAPTION_Y, CAPTION_SIZE, WHITE, 800, "semibold")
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
                img = draw_caption(img, text)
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
    p.add_argument("--only-hook", action="store_true", help="Render only the 2.9 s hook.")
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

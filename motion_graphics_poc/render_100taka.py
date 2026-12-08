#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: 2D hook, three 2D scenes and the AI-chat screen segment.

Timeline (20.5 s, see timeline.py): hook 2.9 s | spend 2.3 s | screen 5.7 s | boost 6.8 s | ask 2.8 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the three 2D scenes only, no captions
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 2.9 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264 at 8 Mbps (YouTube's recommended upload bitrate for 1080p30),
no audio; the voice is mixed by mix_100taka_tts.py.

The screen segment shows the prompt from the user's own AI-chat screenshot (cropped to the
chat area by crop_screen.py and stored in assets/screen/chat_prompt.png; only the red
spell-check underline is painted out, on the user's request, and the square brackets around the
product, the price and the shop are cut out, on the reviewer's request). The three posts are the AI's own
answers from the user's screenshots, re-typeset so that they can be read on a phone; post 2 has
one sentence added on the user's request. The product, price, shop and address that the prompt
gives stay on screen under the key line for the whole scene. If the
screenshot is missing, a labelled placeholder is drawn instead, so the draft is always renderable.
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
from PIL import Image, ImageChops, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sprites import ease_out, paste_centered, pill_sprite, text_sprite  # noqa: E402
from timeline import DURATION, SCENES  # noqa: E402
from render_short import (BG, CORAL, CYAN, LIME, MUTED, PANEL2, WHITE, draw_text, pop, shaped_mask,  # noqa: E402
                        smooth, text_fit)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
CAPTION_SIZE, CAPTION_Y = 46, 1262

CAP_SPEND = "আমি হলে এখনই খরচ করতাম না।"
CAP_SCREEN = "AI দিয়ে দোকানের জন্য তিনটি পোস্ট\nবিনা খরচে তৈরি করতাম।"
# (start time in the scene, text): the second half of the sentence starts when the voice reaches the comma
CAP_BOOST = ((0.0, "যে পোস্টে বেশি অর্ডার আসে এবং\nপ্রাথমিক হিসাবেও লাভের সুযোগ থাকে,"),
             (3.85, "১০০ টাকা শুধু সেটিতেই\nবুস্ট করতাম।"))

_TOP = np.array((9, 20, 35), dtype=float)
_BOTTOM = np.array((5, 11, 22), dtype=float)
_RAMP = np.linspace(0, 1, H)[:, None, None]
_GRADIENT = np.repeat((_TOP * (1 - _RAMP) + _BOTTOM * _RAMP).astype(np.uint8), W, axis=1)


def clamp01(x):
    return max(0.0, min(1.0, x))


def background(t):
    img = Image.fromarray(_GRADIENT, "RGB").convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    offset = int((t * 30) % 84)
    for y in range(180 + offset, H, 84):
        for x in range(40, W, 84):
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(19, 36, 54, 255))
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


def put_tip(img, sprite, x, y, alpha=1.0):
    """Composite a sprite so its top-left corner (the cursor tip) sits at (x, y)."""
    if alpha <= 0.004:
        return
    img.alpha_composite(faded(sprite, alpha), (round(x), round(y)))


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


def path(t, keys):
    """Piecewise smooth interpolation through (time, x, y) keys."""
    if t <= keys[0][0]:
        return keys[0][1:]
    for (t0, *p0), (t1, *p1) in zip(keys, keys[1:]):
        if t <= t1:
            k = smooth((t - t0) / (t1 - t0))
            return tuple(a + (b - a) * k for a, b in zip(p0, p1))
    return keys[-1][1:]


def new_layer():
    """A transparent full-frame layer. Translucent shapes must be drawn here and then
    alpha-composited; ImageDraw on an RGBA frame replaces pixels instead of blending."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return layer, ImageDraw.Draw(layer)


def make_note(scale=1.0):
    """A drawn 100-taka note icon (an illustration, not a picture of a real note)."""
    w, h = int(300 * scale), int(150 * scale)
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((2, 2, w - 3, h - 3), radius=int(22 * scale), fill=(22, 44, 58, 255),
                        outline=LIME + (255,), width=max(3, int(6 * scale)))
    m = int(20 * scale)
    d.rounded_rectangle((m, m, m + int(34 * scale), m + int(34 * scale)), radius=int(8 * scale),
                        outline=LIME + (140,), width=max(2, int(3 * scale)))
    mask = shaped_mask("১০০", int(72 * scale))
    s.paste(Image.new("RGBA", mask.size, LIME + (255,)), ((w - mask.width) // 2, (h - mask.height) // 2), mask)
    return s


def make_boost(label="বুস্ট", size=66, fill=(35, 116, 225), fg=WHITE):
    mask = shaped_mask(label, size)
    px, py = int(size * 1.15), int(size * 0.28)
    w, h = mask.width + px * 2, mask.height + py * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill + (255,))
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), (px, py), mask)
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
    mask = shaped_mask(label, int(46 * scale))
    front.paste(Image.new("RGBA", mask.size, WHITE + (255,)), ((w - mask.width) // 2, top + int(84 * scale)), mask)
    return back, front


def make_cross():
    """The two red strokes that cross out the boost button (drawn in one go)."""
    w, h = 460, 210
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.line((30, 30, w - 30, h - 30), fill=CORAL + (255,), width=26)
    d.line((w - 30, 30, 30, h - 30), fill=CORAL + (255,), width=26)
    return s


def make_cursor():
    """A mouse pointer; its tip is at (8, 6)."""
    s = Image.new("RGBA", (84, 104), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    pts = [(8, 6), (8, 80), (27, 63), (41, 96), (54, 90), (40, 58), (65, 58)]
    d.polygon(pts, fill=WHITE + (255,))
    d.line(pts + [pts[0]], fill=(10, 20, 34, 255), width=5, joint="curve")
    return s


def star_points(cx, cy, r):
    k = r * 0.34
    return [(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
            (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)]


BOOST = make_boost()
BOOST_OFF = make_boost(fill=(58, 70, 86), fg=(150, 160, 175))
BOOST_SMALL = make_boost(size=50)
POCKET_BACK, POCKET_FRONT = make_pocket("পকেটে রাখলাম", 1.25)
CROSS = make_cross()
CURSOR = make_cursor()
NOTE_BIG = make_note(1.6)

_rng = random.Random(11)
SPARKLES = [(_rng.uniform(40, W - 40), _rng.uniform(0, H), _rng.uniform(40, 110), _rng.uniform(0, math.tau),
             _rng.uniform(3, 7), _rng.choice((LIME, CYAN, WHITE))) for _ in range(22)]
BURST = [(_rng.uniform(0, math.tau), _rng.uniform(190, 470), _rng.choice((LIME, CYAN, WHITE)),
          _rng.uniform(0.8, 1.25)) for _ in range(22)]


# ----------------------------------------------------------------------------- hook (0-2.9 s)
def ink_bounds(mask):
    """The left and right edge of the drawn pixels of a text mask (the mask itself has side bearings)."""
    a = np.asarray(mask)
    cols = np.where(a.max(axis=0) > 0)[0]
    return int(cols[0]), int(cols[-1]) + 1


def mark_cx(ink_right, sprite, pad, mask, gap):
    """Centre x for a "?" sprite so that its ink starts `gap` px after the ink of the word before it."""
    left, _ = ink_bounds(mask)
    return ink_right + gap - left - pad + sprite.width / 2


MARK_GAP = 16            # space between the ink of a word and its "?" (the review asked for a tight "টাকা?")

HOOK_NOTE = make_note(2.1)
HOOK_L1 = text_sprite("ডিজিটাল মার্কেটিংয়ে", 100, CYAN)[0]
HOOK_BIG, _BIG_PAD = text_sprite("১০০ টাকা", 200, LIME)
HOOK_MARK_SIZE = 190
HOOK_MARK, _HOOK_MARK_PAD = text_sprite("?", HOOK_MARK_SIZE, LIME)
_big_mask = shaped_mask("১০০ টাকা", 200)
_big_w, _big_h = _big_mask.size
_b0, _b1 = ink_bounds(_big_mask)
_hm_mask = shaped_mask("?", HOOK_MARK_SIZE)
_m0, _m1 = ink_bounds(_hm_mask)
BIG_TOTAL = (_b1 - _b0) + MARK_GAP + (_m1 - _m0)       # the line is centred by what is drawn, not by the masks
BIG_X0 = (W - BIG_TOTAL) / 2                            # left edge of the ink of "১০০ টাকা"
BIG_CX = BIG_X0 - _b0 + _big_w / 2
BIG_MARK_CX = mark_cx(BIG_X0 + (_b1 - _b0), HOOK_MARK, _HOOK_MARK_PAD, _hm_mask, MARK_GAP)
BIG_Y, L1_Y = 1025, 830
BIG_MARK_CY = BIG_Y - _big_h / 2 + 0.94 * 200 - (0.94 * HOOK_MARK_SIZE - HOOK_MARK.height / 2)   # same baseline
HOOK_CHIPS = [pill_sprite(txt, 60, WHITE, col + (255,), None, pad_x=34, pad_y=12)
              for txt, col in zip(("বুস্ট", "পোস্ট", "অ্যাড"), ((35, 116, 225), (124, 77, 255), (255, 122, 103)))]
HOOK_CHIP_X = (270, 500, 730)
HOOK_CHIP_Y = 1425
HOOK_CHIP_T = (1.00, 1.20, 1.40)
HOOK_CURSOR_KEYS = [(0.85, 930, 1795), (1.25, 270, 1455), (1.55, 500, 1455), (1.85, 730, 1455),
                    (2.25, 700, 1655), (2.90, 722, 1665)]
Q_SIZE, Q_Y, Q_CX, Q_GAP = 124, 1190, 510, 32
Q_WORDS = ("তুমি", "কী", "করবে")
_q_masks = [shaped_mask(w, Q_SIZE) for w in Q_WORDS]
_q_sprites = [text_sprite(w, Q_SIZE, WHITE)[0] for w in Q_WORDS]
_q_b = [ink_bounds(m) for m in _q_masks]
_q_h = _q_masks[0].height
Q_MARK_SIZE = 190
Q_MARK, _Q_MARK_PAD = text_sprite("?", Q_MARK_SIZE, LIME)
_qm_mask = shaped_mask("?", Q_MARK_SIZE)
_qm0, _qm1 = ink_bounds(_qm_mask)
Q_INK_W = (sum(b - a for a, b in _q_b)
           + sum((_q_masks[i].width - _q_b[i][1]) + Q_GAP + _q_b[i + 1][0] for i in range(2))
           + MARK_GAP + (_qm1 - _qm0))
Q_X0 = Q_CX - Q_INK_W / 2                            # left edge of the ink of "তুমি"
Q_MASK_X0 = Q_X0 - _q_b[0][0]                        # left edge of the first word's mask
Q_WORD_CX = [Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:i]) + _q_masks[i].width / 2 for i in range(3)]
_q_last_left = Q_MASK_X0 + sum(m.width + Q_GAP for m in _q_masks[:2])
Q_MARK_CX = mark_cx(_q_last_left + _q_b[2][1], Q_MARK, _Q_MARK_PAD, _qm_mask, MARK_GAP)
Q_MARK_CY = Q_Y + 0.94 * Q_SIZE - (0.94 * Q_MARK_SIZE - Q_MARK.height / 2)   # same baseline as the words
# The voice says "ডিজিটাল মার্কেটিংয়ে" 0.1-1.2 s, "১০০ টাকা?" 1.3-2.0 s, "তুমি কী করবে?" 2.2-2.9 s:
# each line pulses when it is spoken.
BIG_PULSE_T, Q_PULSE_T = 1.30, 2.14


def bump(t, t0, dur=0.36, amp=0.09):
    """Scale factor 1 -> 1 + amp -> 1 between t0 and t0 + dur."""
    k = (t - t0) / dur
    return 1.0 + amp * math.sin(math.pi * k) if 0 < k < 1 else 1.0


def hook_note_pose(t):
    """The note is thrown toward the viewer, then keeps floating."""
    k = clamp01(t / 0.32)
    e = 1 - (1 - k) ** 3
    sc = 0.42 + 0.58 * pop(k)
    rot = -110 * (1 - e) - 8
    cx = 540 + 70 * (1 - e)
    cy = 510 - 50 * (1 - e)
    if t > 0.32:
        u = t - 0.32
        cy += 12 * math.sin(math.tau * u / 1.7)
        rot += 5 * math.sin(math.tau * u / 2.3)
        sc *= 1 + 0.02 * math.sin(math.tau * u / 1.1)
    return cx, cy, sc, rot


def scene_hook(t):
    """“ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? তুমি কী করবে?” - the whole question is on the first frame,
    the note flies in and the three options pop up."""
    img = background(t)
    fx, fd = new_layer()
    for x0, y0, speed, phase, size, col in SPARKLES:
        y = (y0 - speed * t) % H
        a = 0.30 + 0.25 * math.sin(t * 4 + phase)
        r = size * (0.8 + 0.3 * math.sin(t * 5 + phase))
        fd.ellipse((x0 - r, y - r, x0 + r, y + r), fill=col + (int(255 * max(0.0, a)),))
    tb = (t - 0.24) / 0.55
    if 0 < tb < 1:                                   # burst when the note lands
        dist = 1 - (1 - tb) ** 3
        for ang, reach, col, size in BURST:
            r = size * 9 * (1 - tb) + 2
            x = 540 + math.cos(ang) * reach * dist
            y = 510 + math.sin(ang) * reach * dist * 0.8
            fd.ellipse((x - r, y - r, x + r, y + r), fill=col + (int(255 * (1 - tb)),))
    img.alpha_composite(fx)

    for dt, a in ((0.10, 0.10), (0.065, 0.18), (0.03, 0.28)):   # motion trail of the throw
        if 0 < t - dt < 0.34:
            cx, cy, sc, rot = hook_note_pose(t - dt)
            put(img, rotated(scaled(HOOK_NOTE, sc), rot), cx, cy, a)
    cx, cy, sc, rot = hook_note_pose(t)
    put(img, rotated(scaled(HOOK_NOTE, sc), rot), cx, cy)

    # All three lines are fully visible from the very first frame (it is also the cover frame).
    put(img, HOOK_L1, W / 2, L1_Y)
    b = bump(t, BIG_PULSE_T)
    put(img, scaled(HOOK_BIG, b), BIG_CX, BIG_Y)
    put(img, rotated(scaled(HOOK_MARK, b * (1 + 0.10 * abs(math.sin(math.tau * t / 0.9)))),
                      6 * math.sin(math.tau * t / 1.1)), BIG_MARK_CX, BIG_MARK_CY)
    q = bump(t, Q_PULSE_T, amp=0.07)
    for cx, sprite in zip(Q_WORD_CX, _q_sprites):
        put(img, scaled(sprite, q), cx, Q_Y + _q_h / 2)
    put(img, rotated(scaled(Q_MARK, q * (1 + 0.12 * abs(math.sin(math.tau * t / 0.8)))),
                      9 * math.sin(math.tau * t / 1.1)), Q_MARK_CX, Q_MARK_CY)

    cur = path(t, HOOK_CURSOR_KEYS)
    for i, chip in enumerate(HOOK_CHIPS):
        k = pop(clamp01((t - HOOK_CHIP_T[i]) / 0.26))
        if k <= 0:
            continue
        x = HOOK_CHIP_X[i]
        y = HOOK_CHIP_Y + 6 * math.sin(math.tau * t / 1.2 - i * 0.9)
        hover = max(0.0, 1 - math.hypot(cur[0] - x, cur[1] - y) / 150) if t > HOOK_CURSOR_KEYS[0][0] else 0.0
        put(img, scaled(chip, k * (1 + 0.16 * hover)), x, y - 8 * hover)
    if t > HOOK_CURSOR_KEYS[0][0]:
        put_tip(img, CURSOR, cur[0] - 8, cur[1] - 6)

    ts = (t - 0.26) / 0.22                           # short screen shake on landing
    if 0 < ts < 1:
        amp = 10 * (1 - ts) ** 2
        img = img.transform(img.size, Image.AFFINE,
                            (1, 0, -amp * math.sin(ts * 38), 0, 1, -amp * math.cos(ts * 31)),
                            resample=Image.BILINEAR)
    return img


# ----------------------------------------------------------------------------- spend (2.9-5.2 s)
BTN_Y = 380
POCKET_Y = 880
SAVE_Y = 800                       # top of the "সঞ্চয়" line, above the pocket
CROSS_T = 0.70                     # the voice says "এখনই খরচ করতাম না" from here on (the line starts 0.20 s into the scene)
CROSS_DUR = 0.30
DROP_T, DROP_END = 1.00, 1.55      # the note goes into the pocket while that is said ...
SAVED_T = 1.60                     # ... and is saved
CROSS_OUT_T, CROSS_OUT_DUR = 1.15, 0.25   # the cross fades out while the note is going into the pocket (0.3 s sooner:
                                              # the ninth review asked for the cross to be on screen about 0.3 s less)


def scene_spend(t):
    """“আমি হলে এখনই খরচ করতাম না।” - the boost button is crossed out, the note goes into the pocket."""
    img = background(t)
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
        draw_text(img, "সঞ্চয়", 575, SAVE_Y, 46, LIME, 300)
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
PROMPT_CROP = SCREEN_DIR / "chat_prompt.png"           # written by crop_screen.py
CARD_X, CARD_W = 40, 1000                              # the "screen" card
CARD_CY = 660                                          # ... centred on this line
CARD_H0, CARD_H1 = 730, 1109                           # ... the prompt, then the details and the three posts
CHAT_BG = (33, 33, 33)
PROMPT_BG = (27, 27, 27)                               # the composer's own background inside the crop
SHARP = ImageFilter.UnsharpMask(radius=1.6, percent=70, threshold=2)
# The prompt is shown line by line, enlarged, so that all of it can be read on a phone.
# (box in chat_prompt.png pixels, zoom). The first one is the key line; the two long lines are
# split at a space, so that every piece is 2.5 times the size of the screenshot text.
PROMPT_LINES = [
    ((16, 12, 414, 50), 2.2),      # "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।"
    ((20, 70, 295, 100), 2.5),     # "পণ্য: handbag, দাম: 100 টাকা, দোকান:"
    ((295, 70, 483, 100), 2.5),    # "Rohan bag house, ঠিকানা:"
    ((483, 70, 658, 100), 2.5),    # "Muktagacha Mymensingh"
    ((20, 122, 242, 152), 2.5),    # "প্রতিটি পোস্ট ২-৩ লাইনের হবে।"
    ((242, 122, 534, 152), 2.5),   # "সত্যিকারের ছাড় না থাকলে "বিশেষ অফার""
    ((534, 122, 709, 152), 2.5),   # "বা ছাড়ের কথা লিখবে না।"
]
# The product details of that prompt stay on screen for the whole scene, one field per line, so that
# it is clear where the posts got the product, the price, the shop and the address from.
# (box in chat_prompt.png pixels; the boxes are cut at the spaces between the fields.)
INFO_BOXES = ((20, 70, 131, 100),      # "পণ্য: handbag,"
              (131, 70, 237, 100),     # "দাম: 100 টাকা,"
              (237, 70, 426, 100),     # "দোকান: Rohan bag house,"
              (426, 70, 658, 100))     # "ঠিকানা: Muktagacha Mymensingh"
INFO_ZOOM = 1.6
INFO_Y, INFO_PITCH = 122, 51           # top of the first line, distance between lines (inside the card)
INFO_T = 0.77                          # they appear as the composer folds away
SEND_BTN_BOX = (728, 165, 768, 205)                    # the blue send button inside chat_prompt.png
SEND_BTN_SIZE = 56
PROMPT_BOX = (30, 140, 970, 700)                       # the composer box inside the card
LINE_X = 56                                            # left edge of the enlarged lines
LINE_Y = (164, 247, 330, 413, 496, 579)                 # top of each enlarged line
SEND_T = 0.50                                          # the send button is tapped
GROW_T = 0.63                                          # the card grows into the list of posts
FOLD_DUR = 0.30                                        # ... while the composer folds away
# The three posts are the AI's own answers to the prompt above, as they are in the user's
# screenshots (Screenshot 2026-12-06 081736.png and 081746.png), re-typeset so that they can be
# read on a phone. Each one names the product, its price and the shop with its address.
# The one exception is the call to action in post 2: "অর্ডার করতে ইনবক্স করুন।" is not in the AI's
# answer; the reviewer asked for it and the user approved it on 2026-12-07.
# (tag, headline, price, sentence after the price or None, shop with its address)
POSTS = (
    ("পোস্ট ১", "সুন্দর Handbag খুঁজছেন?", "আপনার পছন্দের Handbag মাত্র ১০০ টাকা!", None,
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("পোস্ট ২", "আপনার প্রতিদিনের সঙ্গী হোক সুন্দর একটি Handbag!", "দাম মাত্র ১০০ টাকা।",
     "অর্ডার করতে ইনবক্স করুন।",
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
    ("পোস্ট ৩", "পছন্দের Handbag নিতে চলে আসুন আমাদের দোকানে!", "মূল্য: মাত্র ১০০ টাকা।", None,
     "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ।"),
)
CARD_COL = (CYAN, LIME, CORAL)
POST_X, POST_W = 30, 940                               # the post cards, inside the chat card
HERO_Y, HERO_H = 337, 336                              # post 1 is shown large ...
PREVIEW_Y, PREVIEW_H, PREVIEW_GAP = 717, 176, 16       # ... posts 2 and 3 as smaller previews below it
HERO_T = 1.12                                          # when post 1 arrives
MORE_T = 1.62                                          # "আরও ২টি পোস্ট তৈরি হয়েছে।": the other two need not be read
PREVIEW_T = (1.77, 2.07)                               # when the two previews arrive (just before "তিনটি পোস্ট" is
                                                       # said); all three then stay for 3.6 s
READ_T = (4.40, 4.80, 5.20)                            # ... and in the reading beat after the line each one is outlined in turn
POST_TEXT_X = 92                                       # left edge of the text in the large post
SOFT = (214, 224, 234)
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 40, CYAN, (14, 30, 46, 235), (46, 77, 91))
MORE_LABEL = pill_sprite("আরও ২টি পোস্ট তৈরি হয়েছে।", 28, SOFT, (14, 30, 46, 255), (46, 77, 91), pad_y=5)
MORE_Y = (HERO_Y + HERO_H + PREVIEW_Y) // 2 - MORE_LABEL.height // 2     # its top edge, between post 1 and the previews
COIN_MARK = shaped_mask("৳", 40)


def draw_text_left(img, text, x, y, size, color, max_width):
    """Like draw_text, but with the left edge of the text at x."""
    size = text_fit(text, max_width, size)
    w = shaped_mask(text, size).width
    draw_text(img, text, x + w / 2, y, size, color, max_width)
    return w


def draw_coin(d, cx, cy, s=1.0, alpha=255):
    """A taka coin: the price in the posts, the profit in the boost scene (an illustration)."""
    r = 31 * s
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(14, 30, 46, alpha), outline=LIME + (alpha,), width=max(2, int(4 * s)))
    m = COIN_MARK.resize((max(1, round(COIN_MARK.width * s)), max(1, round(COIN_MARK.height * s))), Image.LANCZOS)
    d.bitmap((round(cx - m.width / 2), round(cy - m.height / 2)), m, fill=LIME + (alpha,))


def draw_bubble(d, cx, cy, s=1.0, col=CYAN, alpha=255):
    """A chat bubble with three dots: a message from an interested buyer (an illustration)."""
    w, h = 58 * s, 42 * s
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    d.rounded_rectangle((x0, y0, x1, y1), radius=14 * s, fill=col + (alpha,))
    d.polygon(((x0 + 9 * s, y1 - 3 * s), (x0 + 27 * s, y1 - 3 * s), (x0 + 7 * s, y1 + 13 * s)), fill=col + (alpha,))
    r = 4.2 * s
    for k in (-1, 0, 1):
        d.ellipse((cx + k * 14 * s - r, cy - r, cx + k * 14 * s + r, cy + r), fill=BG + (alpha,))


def icon_bag(d, cx, cy, s, col):
    """A small handbag (the bag emoji of the AI's posts)."""
    lw = max(2, round(3.5 * s))
    d.rounded_rectangle((cx - 18 * s, cy - 8 * s, cx + 18 * s, cy + 17 * s), radius=6 * s, outline=col + (255,), width=lw)
    d.arc((cx - 10 * s, cy - 18 * s, cx + 10 * s, cy + 2 * s), 180, 360, fill=col + (255,), width=lw)


def icon_pin(d, cx, cy, s, col):
    """A location pin (the pin emoji of the AI's posts)."""
    lw = max(2, round(3.5 * s))
    d.ellipse((cx - 12 * s, cy - 20 * s, cx + 12 * s, cy + 4 * s), outline=col + (255,), width=lw)
    d.polygon(((cx - 8 * s, cy), (cx + 8 * s, cy), (cx, cy + 19 * s)), fill=col + (255,))
    d.ellipse((cx - 3.5 * s, cy - 11.5 * s, cx + 3.5 * s, cy - 4.5 * s), fill=col + (255,))


def post_card(w, h, col, radius):
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=(11, 23, 38, 255), outline=col + (255,), width=3)
    return s, d


def make_hero():
    """Post 1, large: the question, the price, and the shop with its address."""
    tag, head, price, _cta, addr = POSTS[0]
    col = CARD_COL[0]
    s, d = post_card(POST_W, HERO_H, col, 28)
    s.alpha_composite(pill_sprite(tag, 30, col, (14, 30, 46, 235), (46, 77, 91)), (28, 16))
    room = POST_W - POST_TEXT_X - 28
    icon_bag(d, 52, 136, 1.0, WHITE)
    draw_text_left(s, head, POST_TEXT_X, 88, 54, WHITE, room)
    draw_coin(d, 52, 220, 0.66)
    draw_text_left(s, price, POST_TEXT_X, 176, 46, LIME, room)
    icon_pin(d, 52, 304, 1.0, SOFT)
    draw_text_left(s, addr, POST_TEXT_X, 262, 42, SOFT, room)
    return s


def make_preview(i):
    """Post 2 or 3, smaller: its headline, its price line and the shop with its address."""
    tag, head, price, cta, addr = POSTS[i]
    col = CARD_COL[i]
    s, d = post_card(POST_W, PREVIEW_H, col, 24)
    s.alpha_composite(pill_sprite(tag, 28, col, (14, 30, 46, 235), (46, 77, 91)), (24, 14))
    draw_text_left(s, head, 174, 18, 34, WHITE, POST_W - 174 - 24)
    draw_coin(d, 44, 94, 0.6)
    w = draw_text_left(s, price, 72, 72, 32, LIME, 420)
    if cta:                                          # the sentence the user asked to add to post 2
        draw_text_left(s, cta, 72 + w + 12, 72, 32, WHITE, POST_W - (72 + w + 12) - 24)
    icon_pin(d, 44, 146, 0.6, SOFT)
    draw_text_left(s, addr, 72, 120, 30, SOFT, POST_W - 72 - 24)
    return s


POST_HERO = make_hero()
POST_PREVIEW = [make_preview(1), make_preview(2)]


def rounded_image(im, radius):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=radius, fill=255)
    im.putalpha(m)
    return im


def load_screen():
    """The enlarged prompt lines, the send button and the product details, cut from the user's screenshot."""
    if not PROMPT_CROP.exists():
        return None
    prompt = Image.open(PROMPT_CROP).convert("RGB")

    def enlarged(box, zoom, radius):
        im = prompt.crop(box)
        im = im.resize((round(im.width * zoom), round(im.height * zoom)), Image.LANCZOS).filter(SHARP)
        return rounded_image(im.convert("RGBA"), radius)

    lines = [enlarged(box, zoom, 14) for box, zoom in PROMPT_LINES]
    info = [enlarged(box, INFO_ZOOM, 10) for box in INFO_BOXES]
    send = prompt.crop(SEND_BTN_BOX).resize((SEND_BTN_SIZE, SEND_BTN_SIZE), Image.LANCZOS)
    return lines, rounded_image(send.convert("RGBA"), SEND_BTN_SIZE // 2), info


def screen_placeholder(t):
    """Used only when the screenshot is missing."""
    img = background(t)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((110, 400, 970, 1180), radius=40, fill=(11, 23, 38, 255), outline=CYAN + (255,), width=4)
    r = 6 + int(4 * abs(math.sin(t * 3)))
    d.rounded_rectangle((465 - r, 470 - r, 615 + r, 730 + r), radius=24, outline=WHITE + (255,), width=6)
    d.line((520, 500, 560, 500), fill=WHITE + (255,), width=6)
    d.ellipse((530, 690, 550, 710), fill=WHITE + (255,))
    draw_text(img, "স্ক্রিন রেকর্ডিং এখানে বসবে", W // 2, 790, 56, WHITE, 780)
    draw_text(img, "AI চ্যাট: প্রম্পট + ৩টি পোস্ট", W // 2, 890, 44, MUTED, 780)
    draw_text(img, "৫.৭ সেকেন্ড", W // 2, 990, 50, CYAN, 780)
    return img


def scene_screen(t, shots):
    """“AI দিয়ে দোকানের জন্য তিনটি পোস্ট বিনা খরচে তৈরি করতাম।” - the prompt is shown large and sent,
    the product details of the prompt stay on screen, then the AI's three posts arrive: the first
    one large, the other two as smaller previews under a line that says two more were made."""
    if shots is None:
        return screen_placeholder(t)
    lines, send, info = shots
    x0 = CARD_X
    grow = smooth((t - GROW_T) / 0.38)                # the composer box grows into a list of posts
    ch = round(CARD_H0 + (CARD_H1 - CARD_H0) * grow)
    y0 = CARD_CY - ch // 2
    mask = Image.new("L", (CARD_W, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CARD_W - 1, ch - 1), radius=34, fill=255)
    img = background(t)
    card = Image.new("RGBA", (CARD_W, ch), CHAT_BG + (255,))
    cd = ImageDraw.Draw(card)

    k = smooth((t - GROW_T) / FOLD_DUR)               # the prompt is sent: the composer folds away
    bx0, by0, bx1, by1 = PROMPT_BOX
    if k < 1:
        box = Image.new("RGBA", (bx1 - bx0, by1 - by0), PROMPT_BG + (255,))
        bd = ImageDraw.Draw(box)
        bd.rounded_rectangle((0, 0, bx1 - bx0 - 1, by1 - by0 - 1), radius=26, outline=(78, 78, 78, 255), width=2)
        for line, ly in zip(lines[1:], LINE_Y):
            box.alpha_composite(line, (LINE_X - bx0, ly - by0))
        box.alpha_composite(send, (bx1 - bx0 - send.width - 26, by1 - by0 - send.height - 22))
        comp(card, faded(box, 1 - k), bx0, by0)

    c = ease_out((t - 0.10) / 0.3)                    # the key line stays, large, for the whole scene
    line1 = lines[0]
    lx = (CARD_W - line1.width) / 2
    ly = 30 + 18 * (1 - c)
    if c > 0:
        comp(card, faded(line1, c), lx, ly)
        cd.rounded_rectangle((lx, ly, lx + line1.width - 1, ly + line1.height - 1), radius=18,
                             outline=LIME + (int(255 * c),), width=3)
        if k < 1:                                     # ... with a pointer to the composer while it is there
            tip = lx + 150
            cd.polygon(((tip - 16, ly + line1.height - 1), (tip + 16, ly + line1.height - 1), (tip, ly + line1.height + 15)),
                       fill=LIME + (int(255 * c * (1 - k)),))

    q = smooth((t - INFO_T) / 0.3)                # the product details of the prompt stay on screen
    if q > 0:
        for i, im in enumerate(info):
            comp(card, faded(im, q), LINE_X, INFO_Y + i * INFO_PITCH)

    for i, tp in enumerate((HERO_T,) + PREVIEW_T):    # the three posts arrive one by one
        p = ease_out((t - tp) / 0.36)
        if p <= 0:
            continue
        sprite = POST_HERO if i == 0 else POST_PREVIEW[i - 1]
        py = HERO_Y if i == 0 else PREVIEW_Y + (i - 1) * (PREVIEW_H + PREVIEW_GAP)
        px = POST_X + 120 * (1 - p)
        comp(card, faded(sprite, p), px, py)
        hot = 1 - smooth((t - tp - 0.5) / 0.4)        # the newest post is outlined for a moment
        read = clamp01(1 - abs(t - (READ_T[i] + 0.2)) / 0.22)   # ... and each post again in the reading beat
        glow = max(hot, read)
        if glow > 0:
            cd.rounded_rectangle((px - 4, py - 4, px + POST_W + 3, py + sprite.height + 3), radius=30,
                                 outline=CARD_COL[i] + (int(255 * glow * p),), width=6)

    p = ease_out((t - MORE_T) / 0.3)                # the line between post 1 and the two previews
    if p > 0:
        comp(card, faded(MORE_LABEL, p), (CARD_W - MORE_LABEL.width) / 2, MORE_Y + 8 * (1 - p))

    card.putalpha(ImageChops.multiply(card.getchannel("A"), mask))
    img.alpha_composite(card, (x0, y0))

    tr = (t - SEND_T) / 0.4                           # tap on the send button
    if 0 < tr < 1:
        fx, fd = new_layer()
        cx = x0 + bx1 - 26 - send.width / 2
        cy = y0 + by1 - 22 - send.height / 2
        r = 40 + 70 * tr
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
        img.alpha_composite(fx)

    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x0 + CARD_W - 1, y0 + ch - 1), radius=34, outline=CYAN + (255,), width=4)
    img.alpha_composite(SCREEN_CHIP, (x0, y0 - 80))
    return img


_SCREEN_LAST = {}


def screen_last_frame(shots):
    """The last frame of the screen scene; the boost scene dissolves out of it."""
    if id(shots) not in _SCREEN_LAST:
        _SCREEN_LAST[id(shots)] = scene_screen(SCENES[2][1] - 1 / FPS, shots)
    return _SCREEN_LAST[id(shots)]


# ----------------------------------------------------------------------------- boost (10.9-17.7 s)
ROW_X, ROW_W, ROW_H = 70, 940, 156
ROW_Y = (318, 484, 650)
ROW_CHIP_Y = 108                      # the two answer chips sit on this line of a row
DISSOLVE_T = 0.24                      # the posts of the last scene dissolve into these three rows
# Sample numbers, not a real result: how many people wrote to the shop and how many ordered, per post.
# Post 2 shows that many messages do not mean many orders.
RESP = ((10, 5), (8, 1), (3, 0))
# The line starts 0.25 s before the scene: "যে পোস্টে বেশি অর্ডার আসে" ends at 1.54 s, the next clause
# runs 1.74-3.86 s, and "১০০ টাকা শুধু সেটিতেই বুস্ট করতাম" 4.06-6.16 s. The answers, the choice and the
# calculation now come one after the other (the ninth review: they appeared at once).
CHIP_T = ((0.30, 0.45), (0.55, 0.70), (0.80, 0.95))    # when the two answers pop up on each row
SELECT_T = 1.20                       # post 1 is picked: it has the most orders
LEDGER_T = 1.85                       # the sample calculation for that post
LEDGER_X, LEDGER_Y, LEDGER_W, LEDGER_H = 70, 822, 940, 236
WARN_T = 3.55                         # the warning under the card: what this example does not count
NOTE_T, NOTE_LAND = 4.10, 4.70        # the note flies in and lands on that post ...
PILL_T = 4.75                         # ... and turns into the boost pill
BUDGET_T = 4.95                       # what the 100 taka is: the whole ad budget
BOOST_POS = (ROW_X + ROW_W - 100, ROW_Y[0] + ROW_CHIP_Y)
BOOST_TAP = (640, ROW_Y[0] + ROW_CHIP_Y)
BOOST_CURSOR_KEYS = [(0.70, 1130, 640), (1.12, BOOST_TAP[0], BOOST_TAP[1]), (1.40, BOOST_TAP[0], BOOST_TAP[1]),
                     (1.75, 1130, 560)]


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
LEDGER_TERMS = ((bn(_SALES), "অর্ডারের মূল্য", WHITE), (bn(_COST), "কেনা খরচ", WHITE),
                (bn(_AD), "বিজ্ঞাপন", CYAN), (bn(_SALES - _COST - _AD), "অবশিষ্ট", LIME))
# where the first three numbers come from (the fourth is what the line under the card is about)
LEDGER_HOW = (f"{bn(_ORDERS)}টি অর্ডার × {bn(100)}", f"{bn(_ORDERS)}টি ব্যাগ × {bn(50)}", "সম্ভাব্য বাজেট", None)
LEDGER_SIGNS = ("−", "−", "=")
LEDGER_COL_X = (150, 370, 590, 810)    # centres of the four terms, inside the ledger card
TERM_T = (2.15, 2.50, 2.85, 3.20)      # when each term appears

def make_warning(text, size=34):
    """The line under the calculation that says what this example does not count: a bright pill with a warning sign."""
    mask = shaped_mask(text, size)
    pad_x, pad_y, icon_w, gap = 24, 11, 32, 14
    w, h = mask.width + icon_w + gap + pad_x * 2, mask.height + pad_y * 2
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=WARN_BG, outline=WARN_EDGE + (255,), width=3)
    x0, x1, y0, y1 = pad_x, pad_x + icon_w, h // 2 - 15, h // 2 + 15       # the triangle and its "!"
    cx = (x0 + x1) / 2
    d.polygon(((x0, y1), (cx, y0), (x1, y1)), fill=WARN_FG + (255,))
    d.line((cx, y0 + 11, cx, y0 + 19), fill=WARN_BG[:3] + (255,), width=4)
    d.ellipse((cx - 2.5, y1 - 8, cx + 2.5, y1 - 3), fill=WARN_BG[:3] + (255,))
    s.paste(Image.new("RGBA", mask.size, WARN_FG + (255,)), (pad_x + icon_w + gap, pad_y), mask)
    return s


# the three steps of this scene: a post that costs no ad money -> the most orders before any boost -> the 100 taka boosts that one
STEP_LABELS = ("বিজ্ঞাপন ছাড়া পোস্ট", "বুস্টের আগে বেশি অর্ডার", "১০০ টাকা বুস্ট")
STEP_SIZE = 32
STEP_T = (0.0, 0.4, PILL_T)                       # when each step lights up
STEP_Y, STEP_GAP = 172, 12
STEP_ON = [pill_sprite(s, STEP_SIZE, BG, LIME + (255,), None, pad_x=16, pad_y=8) for s in STEP_LABELS]
STEP_OFF = [pill_sprite(s, STEP_SIZE, MUTED, (15, 29, 48, 235), (46, 77, 91), pad_x=16, pad_y=8) for s in STEP_LABELS]
_arrow_mask = shaped_mask("→", 38)
STEP_ARROW = Image.new("RGBA", _arrow_mask.size, (0, 0, 0, 0))
STEP_ARROW.paste(Image.new("RGBA", _arrow_mask.size, MUTED + (255,)), (0, 0), _arrow_mask)
STEP_ROW_W = sum(p.width for p in STEP_ON) + 2 * (STEP_ARROW.width + 2 * STEP_GAP)
EXAMPLE_LABEL = text_sprite("উদাহরণ · নমুনা সংখ্যা, আসল হিসাব নয়", 34, SOFT)[0]
EXAMPLE_Y = 240                       # centre line of that label
# ... and that the three posts were compared over the same period (a comparison needs one)
EXAMPLE_NOTE = text_sprite("তিনটি পোস্টের সমান সময়ের ফলাফল", 28, SOFT)[0]
EXAMPLE_NOTE_Y = 291                  # centre line of that second line
BUDGET_PILL = pill_sprite("মোট ১০০ টাকা বিজ্ঞাপনের বাজেট", 38, CYAN, (14, 30, 46, 235), (46, 77, 91))
# The warning under the card. The ninth review asked for it to be bigger and brighter and for less
# text on the card, so it is now a bright amber pill with a warning sign, and shorter.
WARN_FG, WARN_BG, WARN_EDGE = (255, 221, 115), (54, 38, 8, 245), (255, 190, 70)
LEDGER_NOTE = make_warning("অর্ডার বাতিল হতে পারে · প্যাকেজিং ও ডেলিভারি খরচ বাদ")
LEDGER_NOTE_Y = LEDGER_Y + LEDGER_H + 10        # top edge of that warning, under the card
BUDGET_Y = LEDGER_NOTE_Y + LEDGER_NOTE.height + 14 + BUDGET_PILL.height // 2   # centre line of the budget pill


def make_row(i):
    """Post i as a compact row: its tag and headline (the answers are added while the scene runs)."""
    tag, head = POSTS[i][:2]
    col = CARD_COL[i]
    s, d = post_card(ROW_W, ROW_H, col, 24)
    s.alpha_composite(pill_sprite(tag, 28, col, (14, 30, 46, 235), (46, 77, 91)), (24, 16))
    draw_text_left(s, head, 174, 18, 34, WHITE, ROW_W - 174 - 24)
    return s


def make_chip(text, icon, col, filled):
    """A small pill with an icon: "ইনবক্স ১০" or "নিশ্চিত অর্ডার ৫"."""
    mask = shaped_mask(text, 32)
    h = 58
    w = mask.width + 80
    s = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    fg = BG if filled else col
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(col if filled else (14, 30, 46)) + (255,),
                        outline=col + (255,), width=2)
    if icon == "inbox":
        draw_bubble(d, 36, 26, 0.62, col=fg)
    else:
        icon_bag(d, 36, 30, 0.64, fg)
    s.paste(Image.new("RGBA", mask.size, fg + (255,)), (62, (h - mask.height) // 2), mask)
    return s


def make_ledger():
    """The card that holds the sample calculation; its terms are drawn while the scene runs."""
    s = Image.new("RGBA", (LEDGER_W, LEDGER_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, LEDGER_W - 1, LEDGER_H - 1), radius=28, fill=PANEL2 + (255,), outline=(64, 96, 118, 255), width=3)
    draw_text_left(s, "নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ", 28, 16, 32, CYAN, 884)
    return s


ROW_SPRITES = [make_row(i) for i in range(3)]
ROW_CHIPS = [[make_chip(f"ইনবক্স {bn(inbox)}", "inbox", CYAN, False),
              make_chip(f"নিশ্চিত অর্ডার {bn(orders)}", "order", LIME if orders else MUTED, orders > 0)]
             for inbox, orders in RESP]
LEDGER = make_ledger()
TERM_SPRITES = [(text_sprite(num, 64, col)[0], text_sprite(label, 32, MUTED)[0],
                 text_sprite(how, 26, SOFT)[0] if how else None)
                for (num, label, col), how in zip(LEDGER_TERMS, LEDGER_HOW)]
SIGN_SPRITES = [text_sprite(s, 48, MUTED)[0] for s in LEDGER_SIGNS]


def scene_boost(t, shots):
    """“যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেটিতেই বুস্ট করতাম।”
    - the three posts with their answers (sample numbers), the one with the most orders is picked,
    a sample calculation shows what is left before the costs that are not counted, and the 100 taka
    goes to that post only."""
    img = background(t)
    d = ImageDraw.Draw(img, "RGBA")
    fx, fd = new_layer()
    sx = (W - STEP_ROW_W) / 2                     # the three steps light up one after another
    for i in range(3):
        on = t >= STEP_T[i]
        pill = STEP_ON[i] if on else STEP_OFF[i]
        bump_k = 1 + 0.10 * math.sin(math.pi * clamp01((t - STEP_T[i]) / 0.3)) if on else 1.0
        put(img, scaled(pill, bump_k), sx + pill.width / 2, STEP_Y)
        sx += pill.width
        if i < 2:
            put(img, STEP_ARROW, sx + STEP_GAP + STEP_ARROW.width / 2, STEP_Y)
            sx += STEP_ARROW.width + 2 * STEP_GAP
    put(img, EXAMPLE_LABEL, W / 2, EXAMPLE_Y)
    put(img, EXAMPLE_NOTE, W / 2, EXAMPLE_NOTE_Y)

    for i in range(3):                             # the three posts, with their answers
        y = ROW_Y[i]
        img.alpha_composite(ROW_SPRITES[i], (ROW_X, y))
        cx = ROW_X + 24
        for j, chip in enumerate(ROW_CHIPS[i]):
            if t > CHIP_T[i][j]:
                p = min(pop((t - CHIP_T[i][j]) / 0.22), 1.15)
                put(img, scaled(chip, p), cx + chip.width / 2, y + ROW_CHIP_Y)
            cx += chip.width + 12

    hl = smooth((t - SELECT_T) / 0.35)
    if hl > 0:
        # Dim the inside of the two other posts on a separate layer (ImageDraw on an RGBA
        # frame replaces pixels instead of blending), so they stay visible but clearly not chosen.
        dim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dim)
        for i in (1, 2):
            y = ROW_Y[i]
            dd.rounded_rectangle((ROW_X + 4, y + 4, ROW_X + ROW_W - 5, y + ROW_H - 5), radius=21, fill=BG + (int(130 * hl),))
        img.alpha_composite(dim)
        y = ROW_Y[0]
        glow = 2 * (0.5 + 0.5 * math.sin(math.tau * (t - SELECT_T) / 0.9)) if t > SELECT_T + 0.5 else 0.0
        d.rounded_rectangle((ROW_X - 3, y - 3, ROW_X + ROW_W + 2, y + ROW_H + 2), radius=27, outline=LIME + (255,),
                            width=7 + round(glow))
        if t > SELECT_T + 0.25:
            p = min(pop((t - (SELECT_T + 0.25)) / 0.3), 1.2)
            cx, cy, r = ROW_X + ROW_W - 4, y + 4, 38 * p
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
            d.line([(cx - 17 * p, cy + 2 * p), (cx - 4 * p, cy + 15 * p), (cx + 19 * p, cy - 13 * p)],
                   fill=BG + (255,), width=max(3, int(9 * p)), joint="curve")

    la = smooth((t - LEDGER_T) / 0.3)              # the sample calculation
    if la > 0:
        put(img, LEDGER, W / 2, LEDGER_Y + LEDGER_H / 2 + 24 * (1 - la), la)
        for i, (num, label, how) in enumerate(TERM_SPRITES):
            if t <= TERM_T[i]:
                continue
            ta = smooth((t - TERM_T[i]) / 0.25)
            cx = LEDGER_X + LEDGER_COL_X[i]
            put(img, num, cx, LEDGER_Y + 98 + 14 * (1 - ta), ta)
            put(img, label, cx, LEDGER_Y + 150 + 14 * (1 - ta), ta)
            if how:                                # where this number comes from
                put(img, how, cx, LEDGER_Y + 194 + 14 * (1 - ta), ta)
            if i:                                  # the sign in front of this term
                put(img, SIGN_SPRITES[i - 1], LEDGER_X + (LEDGER_COL_X[i - 1] + LEDGER_COL_X[i]) / 2,
                    LEDGER_Y + 98 + 14 * (1 - ta), ta)
        na = smooth((t - WARN_T) / 0.3)            # the costs that this example does not count
        if na > 0:
            put(img, LEDGER_NOTE, W / 2, LEDGER_NOTE_Y + LEDGER_NOTE.height / 2 + 10 * (1 - na), na)

    if t >= NOTE_T:                                # the note lands on the chosen post and becomes the boost pill
        p = ease_out((t - NOTE_T) / (NOTE_LAND - NOTE_T))
        cx = 540 + (BOOST_POS[0] - 540) * p
        cy = -150 + (BOOST_POS[1] + 150) * p
        a = 1 - smooth((t - (NOTE_LAND + 0.05)) / 0.25)
        if a > 0:
            note = make_note(0.8).rotate(-20 * (1 - p), resample=Image.BICUBIC, expand=True)
            put(img, note, cx, cy, a)
        b = smooth((t - PILL_T) / 0.3)
        pulse = 1 + 0.07 * math.sin(math.tau * (t - PILL_T - 0.3) / 0.8) if t > PILL_T + 0.3 else 1.0
        pill = scaled(BOOST_SMALL, pulse)
        put(img, pill, BOOST_POS[0], BOOST_POS[1], b)
        if t > PILL_T + 0.3:                        # the boost pill keeps sending out a ripple
            tr = ((t - PILL_T - 0.3) % 0.8) / 0.8
            e = 36 * tr
            fd.rounded_rectangle((BOOST_POS[0] - pill.width / 2 - e, BOOST_POS[1] - pill.height / 2 - e,
                                  BOOST_POS[0] + pill.width / 2 + e, BOOST_POS[1] + pill.height / 2 + e),
                                 radius=pill.height / 2 + e, outline=LIME + (int(200 * (1 - tr)),), width=5)
    if t > BUDGET_T:                                # what the 100 taka is: the whole ad budget
        p = min(pop((t - BUDGET_T) / 0.3), 1.1)
        put(img, scaled(BUDGET_PILL, p), W / 2, BUDGET_Y)

    tr = (t - (SELECT_T - 0.02)) / 0.42            # the tap that picks the post
    if 0 < tr < 1:
        r = 18 + 70 * tr
        fd.ellipse((BOOST_TAP[0] - r, BOOST_TAP[1] - r, BOOST_TAP[0] + r, BOOST_TAP[1] + r),
                   outline=WHITE + (int(230 * (1 - tr)),), width=6)
    img.alpha_composite(fx)
    t0, t1 = BOOST_CURSOR_KEYS[0][0], BOOST_CURSOR_KEYS[-1][0]
    if t0 < t < t1:
        cx, cy = path(t, BOOST_CURSOR_KEYS)
        put_tip(img, CURSOR, cx - 8, cy - 6, 1 - smooth((t - (t1 - 0.2)) / 0.2))

    k = smooth(t / DISSOLVE_T)                     # ... out of the last frame of the screen scene
    if k < 1:
        put(img, screen_last_frame(shots), W / 2, H / 2, 1 - k)
    return img


# ----------------------------------------------------------------------------- ask (17.7-20.5 s)
ASK_L0 = text_sprite("ডিজিটাল মার্কেটিংয়ের জন্য", 62, SOFT)[0]     # what the 100 taka is for
ASK_L1 = text_sprite("১০০ টাকা পেলে তুমি", 80, WHITE)[0]
ASK_Q = text_sprite("কী করতে", 132, LIME)[0]
ASK_QY = 968                        # centre line of the big question
ASK_MARK_SIZE = 170
ASK_MARK, _ASK_MARK_PAD = text_sprite("?", ASK_MARK_SIZE, LIME)
ASK_MARK_CY = ASK_QY + 0.94 * 132 - (0.94 * ASK_MARK_SIZE - ASK_MARK.height / 2)
_aq_mask = shaped_mask("কী করতে", 132)
_aq0, _aq1 = ink_bounds(_aq_mask)
_am_mask = shaped_mask("?", ASK_MARK_SIZE)
_am0, _am1 = ink_bounds(_am_mask)
ASK_INK_W = (_aq1 - _aq0) + MARK_GAP + (_am1 - _am0)
ASK_QX = W / 2 - ASK_INK_W / 2 - _aq0             # left edge of the mask of "কী করতে"
ASK_MARK_CX = mark_cx(ASK_QX + _aq1, ASK_MARK, _ASK_MARK_PAD, _am_mask, MARK_GAP)
ASK_PILL = pill_sprite("কমেন্টে বলো", 44, CYAN, (14, 30, 46, 235), (46, 77, 91))


def scene_ask(t):
    """“তুমি ১০০ টাকা পেলে কী করতে?” - the closing question, on screen with its context."""
    img = background(t)
    bob = math.sin(t * 3.2) * 12
    put(img, rotated(NOTE_BIG, 4 * math.sin(math.tau * t / 2.4)), W / 2, 545 + bob)
    a0 = smooth(t / 0.25)
    paste_centered(img, ASK_L0, W / 2, 748 + int((1 - a0) * 30), a0)
    a1 = smooth((t - 0.10) / 0.3)
    paste_centered(img, ASK_L1, W / 2, 840 + int((1 - a1) * 40), a1)
    a2 = smooth((t - 0.35) / 0.3)
    paste_centered(img, ASK_Q, ASK_QX + ASK_Q.width / 2, ASK_QY + int((1 - a2) * 40), a2)
    if a2 > 0:
        s = 1 + 0.05 * abs(math.sin(math.tau * t / 0.8))
        put(img, rotated(scaled(ASK_MARK, s), 5 * math.sin(math.tau * t / 1.1)), ASK_MARK_CX, ASK_MARK_CY, a2)
    a3 = smooth((t - 0.40) / 0.3)
    pulse = 1 + 0.03 * math.sin(math.tau * (t - 1.1) / 0.9) if t > 1.1 else 1.0
    put(img, scaled(ASK_PILL, pulse), W / 2, 1245 + ASK_PILL.height / 2, a3)
    return img


# ----------------------------------------------------------------------------- assembly
def draw_caption(img, text):
    img = img.convert("RGBA")
    mask = shaped_mask(text, CAPTION_SIZE)
    x = (W - mask.width) // 2
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((x - 30, CAPTION_Y - 20, x + mask.width + 30, CAPTION_Y + mask.height + 20), radius=30,
                        fill=(3, 10, 19, 232), outline=(59, 81, 99, 200), width=3)
    draw_text(img, text, W // 2, CAPTION_Y, CAPTION_SIZE, WHITE, 800)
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
    p.add_argument("--only-2d", action="store_true", help="Render only the three 2D scenes, without captions.")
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

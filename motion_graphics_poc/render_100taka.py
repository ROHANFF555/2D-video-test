#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: 2D hook, three 2D scenes and the AI-chat screen segment.

Timeline (18.5 s, see timeline.py): hook 2.9 s | spend 2.4 s | screen 4.7 s | boost 5.5 s | ask 3.0 s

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
spell-check underline is painted out, on the user's request). The three posts are example
posts written for this video. If the screenshot is missing, a labelled placeholder is drawn
instead, so the draft is always renderable.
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
CAP_BOOST = ((0.0, "প্রকৃত ক্রেতার সাড়া ও লাভের সম্ভাবনা\nযেখানে বেশি,"),
             (3.40, "১০০ টাকা শুধু সেই পোস্টেই\nবুস্ট করতাম।"))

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
HOOK_NOTE = make_note(2.1)
HOOK_L1 = text_sprite("ডিজিটাল মার্কেটিংয়ে", 100, CYAN)[0]
HOOK_BIG = text_sprite("১০০ টাকা", 200, LIME)[0]
HOOK_MARK_SIZE = 190
HOOK_MARK = text_sprite("?", HOOK_MARK_SIZE, LIME)[0]
_big_w, _big_h = shaped_mask("১০০ টাকা", 200).size
BIG_MARK_GAP = 2                                    # the "?" glyph carries its own side bearing
BIG_TOTAL = _big_w + BIG_MARK_GAP + HOOK_MARK.width - 6
BIG_X0 = (W - BIG_TOTAL) / 2
BIG_CX = BIG_X0 + _big_w / 2
BIG_MARK_CX = BIG_X0 + _big_w + BIG_MARK_GAP + HOOK_MARK.width / 2 - 6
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
Q_MARK_SIZE = 190
Q_MARK = text_sprite("?", Q_MARK_SIZE, LIME)[0]
Q_MARK_GAP = 8
Q_TOTAL = sum(m.width for m in _q_masks) + Q_GAP * 2 + Q_MARK_GAP + Q_MARK.width - 6
Q_MARK_CX = Q_CX + Q_TOTAL / 2 - Q_MARK.width / 2 + 6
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
    x = Q_CX - Q_TOTAL / 2
    for mask, sprite in zip(_q_masks, _q_sprites):
        put(img, scaled(sprite, q), x + mask.width / 2, Q_Y + mask.height / 2)
        x += mask.width + Q_GAP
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


# ----------------------------------------------------------------------------- spend (2.9-5.3 s)
BTN_Y = 380
POCKET_Y = 880
SAVE_Y = 800                       # top of the "সঞ্চয়" line, above the pocket


def scene_spend(t):
    """“আমি হলে এখনই খরচ করতাম না।” - the boost button is crossed out, the note goes into the pocket."""
    img = background(t)
    fx, fd = new_layer()
    px, py = (W - POCKET_BACK.width) // 2, POCKET_Y
    img.alpha_composite(POCKET_BACK, (px, py))
    p = smooth((t - 0.9) / 0.9)
    bob = 5 * math.sin(math.tau * (t - 1.8) / 0.9) if t > 1.8 else 0.0
    ny = 720 + (py + 105 - 720) * p + bob          # ends inside the pocket, behind its front panel
    note = make_note(1.5 - 0.4 * p)
    img.alpha_composite(note, (int(W / 2 - note.width / 2), int(ny - note.height / 2)))
    img.alpha_composite(POCKET_FRONT, (px, py))

    put(img, scaled(BOOST if t < 0.62 else BOOST_OFF, 0.55 + 0.45 * pop(clamp01(t / 0.24))), W / 2, BTN_Y)
    c1 = smooth((t - 0.25) / 0.17)
    c2 = smooth((t - 0.42) / 0.18)
    x0, y0, x1, y1 = W // 2 - 200, BTN_Y - 78, W // 2 + 200, BTN_Y + 78
    if 0 < c1 and t < 0.62:
        d = ImageDraw.Draw(img)
        d.line((x0, y0, x0 + (x1 - x0) * c1, y0 + (y1 - y0) * c1), fill=CORAL + (255,), width=26)
        if c2 > 0:
            d.line((x1, y0, x1 + (x0 - x1) * c2, y0 + (y1 - y0) * c2), fill=CORAL + (255,), width=26)
    elif t >= 0.62:
        put(img, scaled(CROSS, 1 + 0.06 * math.sin(math.tau * (t - 0.62) / 0.8)), W / 2, BTN_Y)
        tr = ((t - 0.62) % 0.9) / 0.9               # "no" signal keeps pulsing out of the button
        e = 70 * tr
        fd.rounded_rectangle((x0 - e, y0 - e, x1 + e, y1 + e), radius=40 + e,
                             outline=CORAL + (int(190 * (1 - tr)),), width=6)
    a = smooth((t - 0.5) / 0.2) * (1 - smooth((t - 1.15) / 0.2))
    if a > 0:                                       # an arrow shows where the note goes
        ay = 520 + 10 * math.sin(math.tau * t / 0.5)
        fd.line((W // 2, ay, W // 2, ay + 44), fill=LIME + (int(255 * a),), width=14)
        fd.polygon(((W // 2 - 30, ay + 40), (W // 2 + 30, ay + 40), (W // 2, ay + 78)), fill=LIME + (int(255 * a),))
    if t > 1.85:                                    # ... and it is saved
        s = min(pop((t - 1.85) / 0.3), 1.15)
        cx, cy, r = 480, SAVE_Y + 24, 26 * s
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
        fd.line([(cx - 11 * s, cy + 1 * s), (cx - 3 * s, cy + 10 * s), (cx + 13 * s, cy - 9 * s)],
                fill=BG + (255,), width=max(3, int(6 * s)), joint="curve")
        draw_text(img, "সঞ্চয়", 575, SAVE_Y, 46, LIME, 300)
    if t > 1.75:                                    # the saved note twinkles
        for i, (sx, sy) in enumerate(((262, 918), (818, 918), (300, 1010), (780, 1010))):
            k = abs(math.sin(math.tau * (t - 1.75) / 0.9 + i * 1.1))
            r = 18 * k
            if r > 2:
                fd.polygon(star_points(sx, sy, r), fill=LIME + (int(255 * min(1.0, k + 0.2)),))
    img.alpha_composite(fx)
    return img


# ----------------------------------------------------------------------------- screen (5.3-10.0 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PROMPT_CROP = SCREEN_DIR / "chat_prompt.png"           # written by crop_screen.py
CARD_X, CARD_W = 40, 1000                              # the "screen" card
CARD_CY = 740                                          # ... centred on this line
CARD_H0, CARD_H1 = 730, 920                            # ... the prompt, then the three posts
CHAT_BG = (33, 33, 33)
PROMPT_BG = (27, 27, 27)                               # the composer's own background inside the crop
SHARP = ImageFilter.UnsharpMask(radius=1.6, percent=70, threshold=2)
# The prompt is shown line by line, enlarged, so that all of it can be read on a phone.
# (box in chat_prompt.png pixels, zoom). The first one is the key line; the two long lines are
# split at a space, so that every piece is 2.5 times the size of the screenshot text.
PROMPT_LINES = [
    ((16, 12, 414, 50), 2.2),      # "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।"
    ((20, 70, 310, 100), 2.5),     # "পণ্য: [handbag], দাম: [100] টাকা,"
    ((310, 70, 505, 100), 2.5),    # "দোকান: [Rohan bag house],"
    ((505, 70, 693, 100), 2.5),    # "ঠিকানা: Muktagacha Mymensingh"
    ((20, 122, 242, 152), 2.5),    # "প্রতিটি পোস্ট ২-৩ লাইনের হবে।"
    ((242, 122, 534, 152), 2.5),   # "সত্যিকারের ছাড় না থাকলে "বিশেষ অফার""
    ((534, 122, 709, 152), 2.5),   # "বা ছাড়ের কথা লিখবে না।"
]
SEND_BTN_BOX = (728, 165, 768, 205)                    # the blue send button inside chat_prompt.png
SEND_BTN_SIZE = 56
PROMPT_BOX = (30, 140, 970, 700)                       # the composer box inside the card
LINE_X = 56                                            # left edge of the enlarged lines
LINE_Y = (164, 247, 330, 413, 496, 579)                 # top of each enlarged line
SEND_T = 1.30                                          # the send button is tapped
GROW_T = 1.55                                          # the card grows into the list of posts
# The three example posts (written for this video, not taken from a screenshot). Each one sells in
# its own way: 1 asks a question, 2 gives a reason to want the bag, 3 invites people to the shop.
# No price and no discount is claimed: the prompt screenshot only has placeholders for those.
POSTS = (
    ("পোস্ট ১ · কৌতূহল", "সুন্দর Handbag খুঁজছেন?", "পছন্দের ব্যাগটি হয়তো এখানেই আছে…"),
    ("পোস্ট ২ · সুবিধা", "প্রতিদিনের সঙ্গী, সহজে বহনযোগ্য", "দাম জানতে ইনবক্স করুন"),
    ("পোস্ট ৩ · দোকানে আহ্বান", "চলে আসুন আমাদের দোকানে", "Rohan Bag House, মুক্তাগাছা, ময়মনসিংহ"),
)
POST_T = (1.90, 2.45, 3.00)                            # when each post arrives ("তিনটি পোস্ট")
POST_W, POST_H, POST_GAP, POST_Y0 = 940, 236, 16, 140
POST_TEXT_X = 234                                      # left edge of the label and the two lines
POST_ROOM = POST_W - POST_TEXT_X - 24
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 40, CYAN, (14, 30, 46, 235), (46, 77, 91))


def rounded_image(im, radius):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=radius, fill=255)
    im.putalpha(m)
    return im


def make_post(i):
    """One example post as a card: bag picture, the kind of post, its headline and second line."""
    label, head, sub = POSTS[i]
    col = CARD_COL[i]
    s = Image.new("RGBA", (POST_W, POST_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    d.rounded_rectangle((0, 0, POST_W - 1, POST_H - 1), radius=28, fill=(11, 23, 38, 255), outline=col + (255,), width=3)
    d.rounded_rectangle((20, 28, 190, 208), radius=22, fill=(16, 32, 50, 255), outline=col + (170,), width=3)
    card_icon(d, i, 105, 118, col)
    s.alpha_composite(pill_sprite(label, 30, col, (14, 30, 46, 235), (46, 77, 91)), (POST_TEXT_X, 20))
    for text, y, size, color in ((head, 78, 50, WHITE), (sub, 150, 40, (214, 224, 234))):
        size = text_fit(text, POST_ROOM, size)
        w = shaped_mask(text, size).width
        draw_text(s, text, POST_TEXT_X + w / 2, y, size, color, POST_ROOM)
    return s


def load_screen():
    """The enlarged prompt lines and the send button, cut from the user's screenshot."""
    if not PROMPT_CROP.exists():
        return None
    prompt = Image.open(PROMPT_CROP).convert("RGB")
    lines = []
    for box, zoom in PROMPT_LINES:
        im = prompt.crop(box)
        im = im.resize((round(im.width * zoom), round(im.height * zoom)), Image.LANCZOS).filter(SHARP)
        lines.append(rounded_image(im.convert("RGBA"), 14))
    send = prompt.crop(SEND_BTN_BOX).resize((SEND_BTN_SIZE, SEND_BTN_SIZE), Image.LANCZOS)
    return lines, rounded_image(send.convert("RGBA"), SEND_BTN_SIZE // 2)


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
    draw_text(img, "৪.৭ সেকেন্ড", W // 2, 990, 50, CYAN, 780)
    return img


def scene_screen(t, shots):
    """“AI দিয়ে দোকানের জন্য তিনটি পোস্ট বিনা খরচে তৈরি করতাম।” - the prompt is shown large and sent,
    then three different example posts arrive one after another."""
    if shots is None:
        return screen_placeholder(t)
    lines, send = shots
    x0 = CARD_X
    grow = smooth((t - GROW_T) / 0.38)                # the composer box grows into a list of posts
    ch = round(CARD_H0 + (CARD_H1 - CARD_H0) * grow)
    y0 = CARD_CY - ch // 2
    mask = Image.new("L", (CARD_W, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CARD_W - 1, ch - 1), radius=34, fill=255)
    img = background(t)
    card = Image.new("RGBA", (CARD_W, ch), CHAT_BG + (255,))
    cd = ImageDraw.Draw(card)

    k = smooth((t - GROW_T) / 0.34)                   # the prompt is sent: the composer folds away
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

    for i, tp in enumerate(POST_T):                   # the three posts arrive one by one
        p = ease_out((t - tp) / 0.4)
        if p <= 0:
            continue
        px = (CARD_W - POST_W) / 2 + 160 * (1 - p)
        py = POST_Y0 + i * (POST_H + POST_GAP)
        comp(card, faded(POST_SPRITES[i], p), px, py)
        hot = 1 - smooth((t - tp - 0.5) / 0.4)        # the newest post is outlined for a moment
        if hot > 0:
            cd.rounded_rectangle((px - 4, py - 4, px + POST_W + 3, py + POST_H + 3), radius=32,
                                 outline=CARD_COL[i] + (int(255 * hot * p),), width=6)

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
    img.alpha_composite(SCREEN_CHIP, (x0, y0 - 94))
    return img


# ----------------------------------------------------------------------------- boost (10.0-15.5 s)
CARD_L, CARD_R, CARD_H = 230, 850, 250
CARD_Y = (300, 580, 860)
CARD_COL = (CYAN, LIME, CORAL)
# Message bubbles per post: when each one pops up. The middle post gets the most interest.
BUBBLES = ((0.70,), (1.00, 1.30, 1.60), (0.85,))
COIN_T = 1.9                            # a taka coin appears on the middle post: a sale there could leave a profit
BUBBLE_DX, BUBBLE_GAP = 36, 80         # first bubble's offset from the text column, spacing between them
SELECT_T = 2.7                          # the post with the most messages is picked
NOTE_T, NOTE_LAND = 3.4, 4.2            # the note flies in and lands on that post ...
PILL_T = 4.25                           # ... and turns into the boost pill
BOOST_Y = 660          # where the note lands on the middle card and turns into the boost pill
BOOST_TAP = (760, 690)
BOOST_CURSOR_KEYS = [(2.15, 1010, 1560), (2.65, BOOST_TAP[0], BOOST_TAP[1]), (2.95, BOOST_TAP[0], BOOST_TAP[1]),
                     (3.35, 1120, 1380)]

# the three steps of this scene: publish for free -> real buyers respond -> the 100 taka only boosts that one
STEP_LABELS = ("ফ্রি পোস্ট", "প্রকৃত ক্রেতার সাড়া", "১০০ টাকা বুস্ট")
STEP_T = (0.0, 0.5, PILL_T)                       # when each step lights up
STEP_Y, STEP_GAP = 236, 14
STEP_ON = [pill_sprite(s, 38, BG, LIME + (255,), None, pad_x=26, pad_y=8) for s in STEP_LABELS]
STEP_OFF = [pill_sprite(s, 38, MUTED, (15, 29, 48, 235), (46, 77, 91), pad_x=26, pad_y=8) for s in STEP_LABELS]
_arrow_mask = shaped_mask("→", 38)
STEP_ARROW = Image.new("RGBA", _arrow_mask.size, (0, 0, 0, 0))
STEP_ARROW.paste(Image.new("RGBA", _arrow_mask.size, MUTED + (255,)), (0, 0), _arrow_mask)
STEP_ROW_W = sum(p.width for p in STEP_ON) + 2 * (STEP_ARROW.width + 2 * STEP_GAP)


def card_icon(d, i, cx, cy, col):
    """Three bag shapes: the example shop sells bags."""
    d.rounded_rectangle((cx - 54, cy - 28, cx + 54, cy + 68), radius=12, outline=col + (255,), width=5)
    if i == 0:      # handbag with one curved handle
        d.arc((cx - 26, cy - 70, cx + 26, cy - 8), 180, 360, fill=col + (255,), width=6)
    elif i == 1:    # tote with two straight handles
        d.line((cx - 22, cy - 28, cx - 22, cy - 66), fill=col + (255,), width=6)
        d.line((cx + 22, cy - 28, cx + 22, cy - 66), fill=col + (255,), width=6)
    else:           # backpack with a top loop and a front pocket
        d.arc((cx - 16, cy - 62, cx + 16, cy - 20), 180, 360, fill=col + (255,), width=6)
        d.rounded_rectangle((cx - 26, cy + 14, cx + 26, cy + 50), radius=8, outline=col + (255,), width=4)


POST_SPRITES = [make_post(i) for i in range(3)]      # the three example posts of the screen scene
COIN_MARK = shaped_mask("৳", 40)
COST_NOTE = text_sprite("১০০ টাকা = শুধু বুস্টের খরচ", 34, CYAN)[0]


def draw_coin(d, cx, cy, s=1.0, alpha=255):
    """A taka coin: the post where a sale could leave a profit (an illustration)."""
    r = 31 * s
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(14, 30, 46, alpha), outline=LIME + (alpha,), width=max(2, int(4 * s)))
    m = COIN_MARK.resize((max(1, round(COIN_MARK.width * s)), max(1, round(COIN_MARK.height * s))), Image.LANCZOS)
    d.bitmap((round(cx - m.width / 2), round(cy - m.height / 2)), m, fill=LIME + (alpha,))


def draw_card(d, i, dx=0):
    y, col = CARD_Y[i], CARD_COL[i]
    d.rounded_rectangle((CARD_L + dx, y, CARD_R + dx, y + CARD_H), radius=30, fill=PANEL2 + (255,), outline=col + (255,), width=3)
    tx0, ty0 = CARD_L + 24 + dx, y + 24
    d.rounded_rectangle((tx0, ty0, tx0 + 170, ty0 + 202), radius=22, fill=(11, 23, 38, 255), outline=col + (170,), width=3)
    card_icon(d, i, tx0 + 85, ty0 + 101, col)
    bx = CARD_L + 222 + dx
    for k, frac in enumerate((0.9, 0.62)):
        by = y + 52 + k * 42
        d.rounded_rectangle((bx, by, bx + int(360 * frac), by + 20), radius=10, fill=(96, 122, 142, 255))
    return bx, y + 178


def draw_bubble(d, cx, cy, s=1.0, col=CYAN, alpha=255):
    """A chat bubble with three dots: a message from an interested buyer (an illustration)."""
    w, h = 58 * s, 42 * s
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    d.rounded_rectangle((x0, y0, x1, y1), radius=14 * s, fill=col + (alpha,))
    d.polygon(((x0 + 9 * s, y1 - 3 * s), (x0 + 27 * s, y1 - 3 * s), (x0 + 7 * s, y1 + 13 * s)), fill=col + (alpha,))
    r = 4.2 * s
    for k in (-1, 0, 1):
        d.ellipse((cx + k * 14 * s - r, cy - r, cx + k * 14 * s + r, cy + r), fill=BG + (alpha,))


def scene_boost(t):
    """“প্রকৃত ক্রেতার সাড়া ও লাভের সম্ভাবনা যেখানে বেশি, ১০০ টাকা শুধু সেই পোস্টেই বুস্ট করতাম।”
    - three posts, the one with the most messages and a chance of profit gets the note."""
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
    for i in range(3):                             # the posts slide in one after another
        dx = int((1 - ease_out((t - i * 0.08) / 0.42)) * 980)
        bx, hy = draw_card(d, i, dx)
        for k, tb in enumerate(BUBBLES[i]):
            p = pop((t - tb) / 0.22)
            if p > 0:
                beat = 1.0
                if t > tb + 0.25:
                    beat = 1 + 0.08 * math.sin(math.tau * t / 0.7 + k * 1.3 + i)
                draw_bubble(d, bx + BUBBLE_DX + k * BUBBLE_GAP, hy, min(p, 1.2) * beat)
        if i == 1 and t > COIN_T:
            p = pop((t - COIN_T) / 0.25)
            if p > 0:
                beat = 1 + 0.06 * math.sin(math.tau * t / 0.8) if t > COIN_T + 0.3 else 1.0
                draw_coin(d, bx + BUBBLE_DX + 3 * BUBBLE_GAP, hy, min(p, 1.2) * beat)
    hl = smooth((t - SELECT_T) / 0.4)
    if hl > 0:
        # Dim the inside of the two other posts on a separate layer (ImageDraw on an RGBA
        # frame replaces pixels instead of blending), so they stay visible but clearly not chosen.
        dim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dim)
        for i in (0, 2):
            y = CARD_Y[i]
            dd.rounded_rectangle((CARD_L + 5, y + 5, CARD_R - 5, y + CARD_H - 5), radius=26, fill=BG + (int(125 * hl),))
        img.alpha_composite(dim)
        y = CARD_Y[1]
        glow = 2 * (0.5 + 0.5 * math.sin(math.tau * (t - SELECT_T) / 0.9)) if t > SELECT_T + 0.5 else 0.0
        d.rounded_rectangle((CARD_L - 3, y - 3, CARD_R + 3, y + CARD_H + 3), radius=32, outline=LIME + (255,),
                            width=7 + round(glow))
        p = min(pop((t - (SELECT_T + 0.25)) / 0.3), 1.2)
        if p > 0:
            cx, cy, r = CARD_R - 4, y + 4, 38 * p
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
            d.line([(cx - 17 * p, cy + 2 * p), (cx - 4 * p, cy + 15 * p), (cx + 19 * p, cy - 13 * p)],
                   fill=BG + (255,), width=max(3, int(9 * p)), joint="curve")
        fb, fbd = new_layer()                     # messages keep floating up from the chosen post
        for n in range(6):
            u = (t - (SELECT_T + 0.4 + n * 0.3)) / 1.3
            if 0 < u < 1:
                hx = CARD_L + 222 + BUBBLE_DX + (n % 3) * BUBBLE_GAP + 10 * math.sin(u * 6 + n)
                hy2 = y + 178 - 150 * u
                draw_bubble(fbd, hx, hy2, 0.5 + 0.3 * u, alpha=int(230 * (1 - u)))
        img.alpha_composite(fb)                    # ... under the boost pill, so the pill stays readable
    if t >= NOTE_T:
        p = ease_out((t - NOTE_T) / (NOTE_LAND - NOTE_T))
        cx = 540 + (690 - 540) * p
        cy = -150 + (BOOST_Y + 150) * p
        a = 1 - smooth((t - (NOTE_LAND + 0.05)) / 0.25)
        if a > 0:
            note = make_note(0.8).rotate(-20 * (1 - p), resample=Image.BICUBIC, expand=True)
            put(img, note, cx, cy, a)
        b = smooth((t - PILL_T) / 0.3)
        pulse = 1 + 0.07 * math.sin(math.tau * (t - PILL_T - 0.3) / 0.8) if t > PILL_T + 0.3 else 1.0
        pill = scaled(BOOST_SMALL, pulse)
        put(img, pill, 690, BOOST_Y, b)
        if t > PILL_T + 0.3:                        # the boost pill keeps sending out a ripple
            tr = ((t - PILL_T - 0.3) % 0.8) / 0.8
            e = 36 * tr
            fd.rounded_rectangle((690 - pill.width / 2 - e, BOOST_Y - pill.height / 2 - e,
                                  690 + pill.width / 2 + e, BOOST_Y + pill.height / 2 + e),
                                 radius=pill.height / 2 + e, outline=LIME + (int(200 * (1 - tr)),), width=5)
    tr = (t - (SELECT_T - 0.02)) / 0.42            # the tap that picks the middle post
    if 0 < tr < 1:
        r = 18 + 70 * tr
        fd.ellipse((BOOST_TAP[0] - r, BOOST_TAP[1] - r, BOOST_TAP[0] + r, BOOST_TAP[1] + r),
                   outline=WHITE + (int(230 * (1 - tr)),), width=6)
    img.alpha_composite(fx)
    t0, t1 = BOOST_CURSOR_KEYS[0][0], BOOST_CURSOR_KEYS[-1][0]
    if t0 < t < t1:
        cx, cy = path(t, BOOST_CURSOR_KEYS)
        put_tip(img, CURSOR, cx - 8, cy - 6, 1 - smooth((t - (t1 - 0.2)) / 0.2))
    # The cards are an illustration of the idea, not a real result: no numbers, no promise of reach or sales.
    draw_text(img, "উদাহরণ: প্রকৃত ক্রেতার সাড়া · লাভের সম্ভাবনা", W // 2, 1126, 32, MUTED, 900)
    a = smooth((t - (PILL_T + 0.1)) / 0.3)           # what the 100 taka is: the cost of the boost
    if a > 0:
        put(img, faded(COST_NOTE, a), W / 2, 1172 + COST_NOTE.height / 2, a)
    return img


# ----------------------------------------------------------------------------- ask (15.5-18.5 s)
ASK_L1 = text_sprite("১০০ টাকা পেলে তুমি", 80, WHITE)[0]
ASK_Q = text_sprite("কী করতে", 132, LIME)[0]
ASK_MARK_SIZE = 170
ASK_MARK = text_sprite("?", ASK_MARK_SIZE, LIME)[0]
ASK_MARK_CY = 930 + 0.94 * 132 - (0.94 * ASK_MARK_SIZE - ASK_MARK.height / 2)
_ask_w = shaped_mask("কী করতে", 132).width + 20 + shaped_mask("?", 170).width
ASK_QX = W / 2 - _ask_w / 2
ASK_MARK_CX = ASK_QX + _ask_w - shaped_mask("?", 170).width / 2
ASK_PILL = pill_sprite("কমেন্টে বলো", 44, CYAN, (14, 30, 46, 235), (46, 77, 91))


def scene_ask(t):
    """“তুমি ১০০ টাকা পেলে কী করতে?” - the closing question."""
    img = background(t)
    fx, fd = new_layer()
    bob = math.sin(t * 3.2) * 12
    put(img, rotated(NOTE_BIG, 4 * math.sin(math.tau * t / 2.4)), W / 2, 600 + bob)
    a1 = smooth((t - 0.05) / 0.3)
    paste_centered(img, ASK_L1, W / 2, 800 + int((1 - a1) * 40), a1)
    a2 = smooth((t - 0.3) / 0.3)
    paste_centered(img, ASK_Q, ASK_QX + ASK_Q.width / 2, 930 + int((1 - a2) * 40), a2)
    if a2 > 0:
        s = 1 + 0.05 * abs(math.sin(math.tau * t / 0.8))
        put(img, rotated(scaled(ASK_MARK, s), 5 * math.sin(math.tau * t / 1.1)), ASK_MARK_CX, ASK_MARK_CY, a2)
    a3 = smooth((t - 0.75) / 0.3)
    pulse = 1 + 0.03 * math.sin(math.tau * (t - 1.1) / 0.9) if t > 1.1 else 1.0
    put(img, scaled(ASK_PILL, pulse), W / 2, 1210 + ASK_PILL.height / 2, a3)
    for n in range(3):                             # three comment bubbles drift up, quietly (no tap ring)
        u = (t - (1.0 + n * 0.35)) / 1.1
        if 0 < u < 1:
            bx = 300 + n * 240
            by = 1500 - 60 * ease_out(u)
            a = int(190 * smooth(u / 0.25) * (1 - smooth((u - 0.7) / 0.3)))
            if a > 4:
                fd.rounded_rectangle((bx - 95, by - 36, bx + 95, by + 36), radius=24, fill=PANEL2 + (a,),
                                     outline=CYAN + (a,), width=3)
                fd.rounded_rectangle((bx - 66, by - 16, bx + 40, by - 4), radius=6, fill=MUTED + (a,))
                fd.rounded_rectangle((bx - 66, by + 6, bx + 66, by + 18), radius=6, fill=(96, 122, 142, a))
    img.alpha_composite(fx)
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
                img = scene_boost(t)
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
    p.add_argument("--only-hook", action="store_true", help="Render only the 4 s hook.")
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

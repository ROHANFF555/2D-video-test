#!/usr/bin/env python3
"""Render the "১০০ টাকা" Short: 2D hook, three 2D scenes and the AI-chat screen segment.

Timeline (19 s): hook 4 s | spend 3 s | screen 4 s | boost 5 s | ask 3 s

Usage:
  python render_100taka.py                 # full draft with captions
                                          # -> ../outputs/short_100taka_draft.mp4
  python render_100taka.py --only-2d       # the three 2D scenes only, no captions
                                          # -> ../outputs/short_100taka_2d.mp4
  python render_100taka.py --only-hook     # the 4 s hook on its own
                                          # -> ../outputs/hook_100taka_2d.mp4

Everything is 1080x1920, 30 fps, H.264, no audio; the voice is mixed by mix_100taka_tts.py.

The screen segment is built from the user's own AI-chat screenshots, cropped to the chat
area by crop_screen.py and stored in assets/screen/ (chat_prompt.png and chat_post1.png to
chat_post3.png). Nothing is written into the screenshots. If they are missing, a labelled
placeholder is drawn instead, so the draft is always renderable.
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
from render_short import BG, CORAL, CYAN, LIME, MUTED, PANEL2, WHITE, draw_text, pop, shaped_mask, smooth  # noqa: E402

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30
CAPTION_SIZE, CAPTION_Y = 46, 1262

CAP_SPEND = "আমি হলে এখনই খরচ করতাম না।"
CAP_SCREEN = "AI-কে দিয়ে দোকানের তিনটা পোস্ট\nলিখিয়ে ফ্রি দিতাম।"
CAP_BOOST = "মানুষ যেটা নিজে থেকে পছন্দ করে,\n১০০ টাকা শুধু সেটাতেই বুস্ট করতাম।"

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


def make_pocket():
    w, h = 520, 280
    back = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(back).rounded_rectangle((0, 0, w - 1, h - 1), radius=36, fill=(12, 24, 40, 255),
                                           outline=(46, 77, 91, 255), width=3)
    front = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(front)
    d.rounded_rectangle((0, 60, w - 1, h - 1), radius=36, fill=PANEL2 + (255,), outline=(64, 96, 118, 255), width=4)
    for x in range(44, w - 44, 28):
        d.line((x, 98, x + 14, 98), fill=(120, 150, 170, 255), width=3)
    mask = shaped_mask("পকেট", 44)
    front.paste(Image.new("RGBA", mask.size, MUTED + (255,)), ((w - mask.width) // 2, 136), mask)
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


def heart_points(cx, cy, size):
    pts = []
    for i in range(40):
        a = math.tau * i / 40
        x = 16 * math.sin(a) ** 3
        y = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
        pts.append((cx + x * size / 17, cy + y * size / 17))
    return pts


def star_points(cx, cy, r):
    k = r * 0.34
    return [(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
            (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)]


BOOST = make_boost()
BOOST_OFF = make_boost(fill=(58, 70, 86), fg=(150, 160, 175))
BOOST_SMALL = make_boost(size=50)
POCKET_BACK, POCKET_FRONT = make_pocket()
CROSS = make_cross()
CURSOR = make_cursor()
NOTE_BIG = make_note(1.6)

_rng = random.Random(11)
SPARKLES = [(_rng.uniform(40, W - 40), _rng.uniform(0, H), _rng.uniform(40, 110), _rng.uniform(0, math.tau),
             _rng.uniform(3, 7), _rng.choice((LIME, CYAN, WHITE))) for _ in range(22)]
BURST = [(_rng.uniform(0, math.tau), _rng.uniform(190, 470), _rng.choice((LIME, CYAN, WHITE)),
          _rng.uniform(0.8, 1.25)) for _ in range(22)]


# ----------------------------------------------------------------------------- hook (0-4 s)
HOOK_NOTE = make_note(2.3)
HOOK_BIG = text_sprite("১০০ টাকা", 220, LIME)[0]
HOOK_TAG = pill_sprite("ডিজিটাল মার্কেটিং", 68, CYAN, (14, 30, 46, 235), (46, 77, 91))
HOOK_CHIPS = [pill_sprite(txt, 60, WHITE, col + (255,), None, pad_x=34, pad_y=12)
              for txt, col in zip(("বুস্ট", "পোস্ট", "অ্যাড"), ((35, 116, 225), (124, 77, 255), (255, 122, 103)))]
HOOK_CHIP_X = (270, 500, 730)
HOOK_CHIP_Y = 1270
HOOK_CHIP_T = (1.50, 1.75, 2.00)
HOOK_CURSOR_KEYS = [(1.55, 930, 1640), (1.95, 270, 1300), (2.25, 500, 1300), (2.55, 730, 1300),
                    (2.95, 700, 1500), (4.00, 722, 1510)]
Q_SIZE, Q_Y, Q_CX, Q_GAP = 124, 1352, 510, 32
Q_WORDS = ("তুমি", "কী", "করবে")
Q_T = (2.55, 2.88, 3.08)
Q_MARK_T = 3.30
_q_masks = [shaped_mask(w, Q_SIZE) for w in Q_WORDS]
_q_sprites = [text_sprite(w, Q_SIZE, WHITE)[0] for w in Q_WORDS]
_q_pad = max(6, Q_SIZE // 5)
Q_MARK_SIZE = 190
Q_MARK = text_sprite("?", Q_MARK_SIZE, LIME)[0]
Q_TOTAL = sum(m.width for m in _q_masks) + Q_GAP * 3 + Q_MARK.width - 6
Q_MARK_CX = Q_CX + Q_TOTAL / 2 - Q_MARK.width / 2 + 6
Q_MARK_CY = Q_Y + 0.94 * Q_SIZE - (0.94 * Q_MARK_SIZE - Q_MARK.height / 2)   # same baseline as the words


def hook_note_pose(t):
    """The note is thrown toward the viewer, then keeps floating."""
    k = clamp01(t / 0.32)
    e = 1 - (1 - k) ** 3
    sc = 0.42 + 0.58 * pop(k)
    rot = -110 * (1 - e) - 8
    cx = 540 + 70 * (1 - e)
    cy = 470 - 50 * (1 - e)
    if t > 0.32:
        u = t - 0.32
        cy += 12 * math.sin(math.tau * u / 1.7)
        rot += 5 * math.sin(math.tau * u / 2.3)
        sc *= 1 + 0.02 * math.sin(math.tau * u / 1.1)
    return cx, cy, sc, rot


def scene_hook(t):
    """"তোমাকে ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা দিলে তুমি কী করবে?" - the note flies in, the options appear, the question lands."""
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
            y = 470 + math.sin(ang) * reach * dist * 0.8
            fd.ellipse((x - r, y - r, x + r, y + r), fill=col + (int(255 * (1 - tb)),))
    img.alpha_composite(fx)

    for dt, a in ((0.10, 0.10), (0.065, 0.18), (0.03, 0.28)):   # motion trail of the throw
        if 0 < t - dt < 0.34:
            cx, cy, sc, rot = hook_note_pose(t - dt)
            put(img, rotated(scaled(HOOK_NOTE, sc), rot), cx, cy, a)
    cx, cy, sc, rot = hook_note_pose(t)
    put(img, rotated(scaled(HOOK_NOTE, sc), rot), cx, cy)

    # Both words are on screen inside the first third of a second: "১০০ টাকা" and "ডিজিটাল মার্কেটিং".
    put(img, scaled(HOOK_BIG, 0.8 + 0.2 * pop(clamp01(t / 0.28))), 540, 890)
    a = smooth(t / 0.22)
    put(img, HOOK_TAG, 540 - 760 * (1 - ease_out(t / 0.32)), 1112, a)

    cur = path(t, HOOK_CURSOR_KEYS)
    for i, chip in enumerate(HOOK_CHIPS):
        k = pop(clamp01((t - HOOK_CHIP_T[i]) / 0.26))
        if k <= 0:
            continue
        x = HOOK_CHIP_X[i]
        y = HOOK_CHIP_Y + 6 * math.sin(math.tau * t / 1.2 - i * 0.9)
        hover = max(0.0, 1 - math.hypot(cur[0] - x, cur[1] - y) / 150) if t > 1.55 else 0.0
        put(img, scaled(chip, k * (1 + 0.16 * hover)), x, y - 8 * hover)

    x = Q_CX - Q_TOTAL / 2
    for i, (mask, sprite) in enumerate(zip(_q_masks, _q_sprites)):
        k = clamp01((t - Q_T[i]) / 0.26)
        if k > 0:
            yoff = (1 - ease_out(k)) * 46
            img.alpha_composite(faded(sprite, smooth(k)), (round(x - _q_pad), round(Q_Y - _q_pad + yoff)))
        x += mask.width + Q_GAP
    k = clamp01((t - Q_MARK_T) / 0.3)
    if k > 0:
        s = (0.4 + 0.6 * pop(k)) * (1 + 0.12 * abs(math.sin(math.tau * (t - Q_MARK_T) / 0.8)))
        r = 9 * math.sin(math.tau * (t - Q_MARK_T) / 1.1)
        put(img, rotated(scaled(Q_MARK, s), r), Q_MARK_CX, Q_MARK_CY)
        tr = (t - 3.55) / 0.4
        if 0 < tr < 1:                               # the cursor taps the question mark
            fx2, fd2 = new_layer()
            rr = 26 + 70 * tr
            fd2.ellipse((Q_MARK_CX - rr, Q_MARK_CY - rr, Q_MARK_CX + rr, Q_MARK_CY + rr),
                        outline=LIME + (int(220 * (1 - tr)),), width=6)
            img.alpha_composite(fx2)
    if t > 1.55:
        put_tip(img, CURSOR, cur[0] - 8, cur[1] - 6)

    ts = (t - 0.26) / 0.22                           # short screen shake on landing
    if 0 < ts < 1:
        amp = 10 * (1 - ts) ** 2
        img = img.transform(img.size, Image.AFFINE,
                            (1, 0, -amp * math.sin(ts * 38), 0, 1, -amp * math.cos(ts * 31)),
                            resample=Image.BILINEAR)
    return img


# ----------------------------------------------------------------------------- spend (4-7 s)
BTN_Y = 420


def scene_spend(t):
    """"আমি হলে এখনই খরচ করতাম না।" - the boost button is crossed out, the note goes into the pocket."""
    img = background(t)
    fx, fd = new_layer()
    px, py = W // 2 - 260, 940
    img.alpha_composite(POCKET_BACK, (px, py))
    p = smooth((t - 0.9) / 0.9)
    bob = 5 * math.sin(math.tau * (t - 1.8) / 0.9) if t > 1.8 else 0.0
    ny = 720 + (py + 100 - 720) * p + bob          # ends inside the pocket with its top edge peeking out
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
    if t > 1.75:                                    # the saved note twinkles
        for i, (sx, sy) in enumerate(((300, 900), (790, 880), (540, 846))):
            k = abs(math.sin(math.tau * (t - 1.75) / 0.9 + i * 1.1))
            r = 18 * k
            if r > 2:
                fd.polygon(star_points(sx, sy, r), fill=LIME + (int(255 * min(1.0, k + 0.2)),))
    img.alpha_composite(fx)
    return img


# ----------------------------------------------------------------------------- screen (7-11 s)
SCREEN_DIR = ROOT.parent / "assets" / "screen"
PROMPT_CROP = SCREEN_DIR / "chat_prompt.png"
POST_CROPS = [SCREEN_DIR / f"chat_post{i}.png" for i in (1, 2, 3)]   # written by crop_screen.py
CARD_X, CARD_W = 40, 1000                         # the "screen" card
CARD_CY = 740                                      # ... centred on this line
CARD_H0, CARD_H1 = 430, 920                        # ... starts as a composer box, grows for the three answers
CHAT_BG = (33, 33, 33)
SHARP = ImageFilter.UnsharpMask(radius=1.6, percent=70, threshold=2)
PROMPT_ZOOM = 1.25                                # the whole composer box fits the card width, nothing is cut off
SEND_BTN = (747, 184)                             # send button centre inside chat_prompt.png
PROMPT_RULE = (26, 51, 404)                       # underline of the first prompt line in crop pixels: x0, y, x1
POST_ZOOM = 2.2                                   # the three answers fill the card at caption size
POST_GAP = 18
POST_T = (1.15, 1.60, 2.05)                       # the three posts arrive one after another
POST_BADGES = [pill_sprite(f"পোস্ট {n}", 34, LIME, (14, 30, 46, 235), (46, 77, 91))
               for n in ("১", "২", "৩")]
SCREEN_CHIP = pill_sprite("AI চ্যাট: উদাহরণ", 40, CYAN, (14, 30, 46, 235), (46, 77, 91))


def load_screen():
    if not (PROMPT_CROP.exists() and all(p.exists() for p in POST_CROPS)):
        return None
    prompt = Image.open(PROMPT_CROP).convert("RGB")
    posts = []
    for p in POST_CROPS:
        im = Image.open(p).convert("RGB")
        im = im.resize((round(im.width * POST_ZOOM), round(im.height * POST_ZOOM)), Image.LANCZOS).filter(SHARP)
        m = Image.new("L", im.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=24, fill=255)
        im.putalpha(m)
        posts.append(im)
    return prompt, posts


def screen_placeholder(t):
    """Used only when the screenshots are missing."""
    img = background(t)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((110, 400, 970, 1180), radius=40, fill=(11, 23, 38, 255), outline=CYAN + (255,), width=4)
    r = 6 + int(4 * abs(math.sin(t * 3)))
    d.rounded_rectangle((465 - r, 470 - r, 615 + r, 730 + r), radius=24, outline=WHITE + (255,), width=6)
    d.line((520, 500, 560, 500), fill=WHITE + (255,), width=6)
    d.ellipse((530, 690, 550, 710), fill=WHITE + (255,))
    draw_text(img, "স্ক্রিন রেকর্ডিং এখানে বসবে", W // 2, 790, 56, WHITE, 780)
    draw_text(img, "AI চ্যাট: প্রম্পট + ৩টা পোস্ট", W // 2, 890, 44, MUTED, 780)
    draw_text(img, "৪ সেকেন্ড", W // 2, 990, 50, CYAN, 780)
    return img


def scene_screen(t, shots):
    """AI-কে দিয়ে দোকানের তিনটা পোস্ট লিখিয়ে ফ্রি দিতাম।" - the whole prompt is shown, sent, the three posts arrive."""
    if shots is None:
        return screen_placeholder(t)
    prompt_src, posts = shots
    x0 = CARD_X
    grow = smooth((t - 1.02) / 0.38)                # the composer box grows into a full screen for the answers
    ch = round(CARD_H0 + (CARD_H1 - CARD_H0) * grow)
    y0 = CARD_CY - ch // 2
    mask = Image.new("L", (CARD_W, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CARD_W - 1, ch - 1), radius=34, fill=255)
    img = background(t)
    card = Image.new("RGBA", (CARD_W, ch), CHAT_BG + (255,))
    cd = ImageDraw.Draw(card)

    k = smooth((t - 1.02) / 0.34)                  # the prompt is sent and the view moves on
    big = prompt_src.resize((round(prompt_src.width * PROMPT_ZOOM), round(prompt_src.height * PROMPT_ZOOM)),
                            Image.LANCZOS).filter(SHARP)
    px = (CARD_W - big.width) / 2
    py = (CARD_H0 - big.height) / 2 - (CARD_CY - CARD_H0 // 2 - y0) - 460 * k
    comp(card, faded(big, 1 - k), px, py)
    u = smooth((t - 0.12) / 0.5)                   # the first line is underlined while it is read
    if u > 0 and k < 1:
        rx0, ry, rx1 = PROMPT_RULE
        cd.line((px + rx0 * PROMPT_ZOOM, py + ry * PROMPT_ZOOM,
                 px + (rx0 + (rx1 - rx0) * u) * PROMPT_ZOOM, py + ry * PROMPT_ZOOM),
                fill=LIME + (int(255 * (1 - k)),), width=6)

    top = (CARD_H1 - (3 * posts[0].height + 2 * POST_GAP)) / 2 - (CARD_CY + CARD_H1 // 2 - (y0 + ch))
    for i, post in enumerate(posts):
        p = ease_out((t - POST_T[i]) / 0.4)
        if p <= 0:
            continue
        sx = (CARD_W - post.width) / 2
        sy = top + i * (post.height + POST_GAP) + 240 * (1 - p)
        comp(card, faded(post, p), sx, sy)
        cd.rounded_rectangle((sx, sy, sx + post.width - 1, sy + post.height - 1), radius=24,
                             outline=(86, 110, 128, int(255 * p)), width=3)
        badge = POST_BADGES[i]                     # "পোস্ট ১/২/৩" sits in the empty corner of the last line
        comp(card, faded(badge, p), sx + post.width - badge.width - 16, sy + post.height - badge.height - 14)

    card.putalpha(ImageChops.multiply(card.getchannel("A"), mask))
    img.alpha_composite(card, (x0, y0))

    tr = (t - 0.78) / 0.4                          # tap on the send button
    if 0 < tr < 1:
        fx, fd = new_layer()
        cx = x0 + px + SEND_BTN[0] * PROMPT_ZOOM
        cy = y0 + py + SEND_BTN[1] * PROMPT_ZOOM
        r = 40 + 70 * tr
        fd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE + (int(235 * (1 - tr)),), width=8)
        img.alpha_composite(fx)

    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x0 + CARD_W - 1, y0 + ch - 1), radius=34, outline=CYAN + (255,), width=4)
    img.alpha_composite(SCREEN_CHIP, (x0, y0 - 94))
    return img


# ----------------------------------------------------------------------------- boost (11-16 s)
CARD_L, CARD_R, CARD_H = 230, 850, 250
CARD_Y = (330, 620, 910)
CARD_COL = (CYAN, LIME, CORAL)
HEARTS = (1, 3, 1)
HEART_T = ((0.70,), (0.80, 0.95, 1.10), (1.20,))    # after the posts have been published for free
BOOST_Y = 715          # where the note lands on the middle card and turns into the boost pill
BOOST_TAP = (760, 730)
BOOST_CURSOR_KEYS = [(0.75, 1010, 1560), (1.20, BOOST_TAP[0], BOOST_TAP[1]), (1.50, BOOST_TAP[0], BOOST_TAP[1]),
                     (1.95, 1120, 1380)]

# the three steps of this scene: publish for free -> people choose -> the 100 taka only boosts
STEP_LABELS = ("ফ্রি পোস্ট", "মানুষ পছন্দ করে", "১০০ টাকা বুস্ট")
STEP_T = (0.0, 0.65, 2.15)                        # when each step lights up
STEP_Y, STEP_GAP = 272, 14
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


def scene_boost(t):
    """"মানুষ যেটা নিজে থেকে পছন্দ করে, ১০০ টাকা শুধু সেটাতেই বুস্ট করতাম।" - three posts, one gets the note."""
    img = background(t)
    d = ImageDraw.Draw(img, "RGBA")
    fx, fd = new_layer()
    sx = (W - STEP_ROW_W) / 2                     # the three steps light up one after another
    for i in range(3):
        on = t >= STEP_T[i]
        pill = STEP_ON[i] if on else STEP_OFF[i]
        bump = 1 + 0.10 * math.sin(math.pi * clamp01((t - STEP_T[i]) / 0.3)) if on else 1.0
        put(img, scaled(pill, bump), sx + pill.width / 2, STEP_Y)
        sx += pill.width
        if i < 2:
            put(img, STEP_ARROW, sx + STEP_GAP + STEP_ARROW.width / 2, STEP_Y)
            sx += STEP_ARROW.width + 2 * STEP_GAP
    for i in range(3):                             # the posts slide in one after another
        dx = int((1 - ease_out((t - i * 0.08) / 0.42)) * 980)
        bx, hy = draw_card(d, i, dx)
        for k in range(HEARTS[i]):
            p = pop((t - HEART_T[i][k]) / 0.22)
            if p > 0:
                beat = 1.0
                if t > HEART_T[i][k] + 0.25:
                    beat = 1 + 0.12 * math.sin(math.tau * t / 0.7 + k * 1.3 + i)
                d.polygon(heart_points(bx + 28 + k * 68, hy, 24 * min(p, 1.2) * beat), fill=CORAL + (255,))
    hl = smooth((t - 1.3) / 0.4)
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
        glow = 2 * (0.5 + 0.5 * math.sin(math.tau * (t - 1.3) / 0.9)) if t > 1.8 else 0.0
        d.rounded_rectangle((CARD_L - 3, y - 3, CARD_R + 3, y + CARD_H + 3), radius=32, outline=LIME + (255,),
                            width=7 + round(glow))
        p = min(pop((t - 1.45) / 0.3), 1.2)
        if p > 0:
            cx, cy, r = CARD_R - 4, y + 4, 38 * p
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=LIME + (255,))
            d.line([(cx - 17 * p, cy + 2 * p), (cx - 4 * p, cy + 15 * p), (cx + 19 * p, cy - 13 * p)],
                   fill=BG + (255,), width=max(3, int(9 * p)), joint="curve")
        for n in range(8):                         # likes keep floating up from the chosen post
            u = (t - (1.8 + n * 0.42)) / 1.3
            if 0 < u < 1:
                hx = CARD_L + 222 + 28 + (n % 3) * 68 + 10 * math.sin(u * 6 + n)
                hy2 = y + 178 - 150 * u
                fd.polygon(heart_points(hx, hy2, 15 * (0.7 + 0.5 * u)), fill=CORAL + (int(230 * (1 - u)),))
    if t >= 2.1:
        p = ease_out((t - 2.1) / 1.0)
        cx = 540 + (690 - 540) * p
        cy = -150 + (BOOST_Y + 150) * p
        a = 1 - smooth((t - 3.1) / 0.3)
        if a > 0:
            note = make_note(0.8).rotate(-20 * (1 - p), resample=Image.BICUBIC, expand=True)
            put(img, note, cx, cy, a)
        b = smooth((t - 3.15) / 0.3)
        pulse = 1 + 0.07 * math.sin(math.tau * (t - 3.45) / 0.8) if t > 3.45 else 1.0
        pill = scaled(BOOST_SMALL, pulse)
        put(img, pill, 690, BOOST_Y, b)
        if t > 3.45:                               # the boost pill keeps sending out a ripple
            tr = ((t - 3.45) % 0.8) / 0.8
            e = 46 * tr
            fd.rounded_rectangle((690 - pill.width / 2 - e, BOOST_Y - pill.height / 2 - e,
                                  690 + pill.width / 2 + e, BOOST_Y + pill.height / 2 + e),
                                 radius=pill.height / 2 + e, outline=LIME + (int(200 * (1 - tr)),), width=5)
    tr = (t - 1.30) / 0.42                         # the tap that picks the middle post
    if 0 < tr < 1:
        r = 18 + 70 * tr
        fd.ellipse((BOOST_TAP[0] - r, BOOST_TAP[1] - r, BOOST_TAP[0] + r, BOOST_TAP[1] + r),
                   outline=WHITE + (int(230 * (1 - tr)),), width=6)
    img.alpha_composite(fx)
    if 0.75 < t < 1.95:
        cx, cy = path(t, BOOST_CURSOR_KEYS)
        put_tip(img, CURSOR, cx - 8, cy - 6, 1 - smooth((t - 1.75) / 0.2))
    draw_text(img, "উদাহরণ", CARD_R, 1172, 30, MUTED, 200)
    return img


# ----------------------------------------------------------------------------- ask (16-19 s)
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
    """"তুমি ১০০ টাকা পেলে কী করতে?" - the closing question."""
    img = background(t)
    fx, fd = new_layer()
    bob = math.sin(t * 3.2) * 12
    put(img, rotated(NOTE_BIG, 4 * math.sin(math.tau * t / 2.4)), W / 2, 600 + bob)
    a1 = smooth((t + 0.15) / 0.3)
    paste_centered(img, ASK_L1, W / 2, 800 + int((1 - a1) * 40), a1)
    a2 = smooth((t - 0.2) / 0.3)
    paste_centered(img, ASK_Q, ASK_QX + ASK_Q.width / 2, 930 + int((1 - a2) * 40), a2)
    if a2 > 0:
        s = 1 + 0.05 * abs(math.sin(math.tau * t / 0.8))
        put(img, rotated(scaled(ASK_MARK, s), 5 * math.sin(math.tau * t / 1.1)), ASK_MARK_CX, ASK_MARK_CY, a2)
    a3 = smooth((t - 0.8) / 0.3)
    pulse = 1 + 0.03 * math.sin(math.tau * (t - 1.2) / 0.9) if t > 1.2 else 1.0
    put(img, scaled(ASK_PILL, pulse), W / 2, 1210 + ASK_PILL.height / 2, a3)
    for n in range(3):                             # three comment bubbles drift up, quietly (no tap ring)
        u = (t - (1.3 + n * 0.6)) / 1.4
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
    if mode == "hook":
        plan = [("hook", 4.0, None)]
    elif mode == "2d":
        plan = [("spend", 3.0, None), ("boost", 5.0, None), ("ask", 3.0, None)]
    else:
        plan = [("hook", 4.0, None), ("spend", 3.0, CAP_SPEND), ("screen", 4.0, CAP_SCREEN),
                ("boost", 5.0, CAP_BOOST), ("ask", 3.0, None)]
    for name, dur, cap in plan:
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
                img = draw_caption(img, cap)
            yield img.convert("RGB")


def encode(frame_iter, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:", "-an", "-c:v", "libx264", "-preset", "medium",
           "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(output)]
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

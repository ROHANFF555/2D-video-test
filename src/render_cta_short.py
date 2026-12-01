#!/usr/bin/env python3
"""Render a silent, vertical 2D preview about making a social CTA specific.

Run with: python src/render_cta_short.py --output out/cta-clarity-preview.mp4
The user's own voice can be added only after they provide/record it.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import freetype
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import uharfbuzz as hb

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = ROOT / "assets" / "fonts" / "Hind-Siliguri-Bold.ttf"
FONT_DATA = FONT_PATH.read_bytes()
HB_FACE = hb.Face(FONT_DATA)
W, H = 720, 1280
OUT_W, OUT_H = 1080, 1920
FPS = 30
DURATION = 10.8
FRAMES = round(FPS * DURATION)
TEXT_PAD = 6

# A restrained, high-contrast palette that matches the channel's saved navy/cyan look.
NAVY = "#0B1020"
PANEL = "#131D32"
PANEL_2 = "#192840"
WHITE = "#F7F8FC"
MUTED = "#AAB6CB"
CYAN = "#42E6D2"
CYAN_DARK = "#082A31"
AMBER = "#FFB547"
CORAL = "#FF6B73"
LINE = "#2A3851"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def ease_out(value: float) -> float:
    x = clamp(value)
    return 1 - (1 - x) ** 3


def ease_in_out(value: float) -> float:
    x = clamp(value)
    return x * x * (3 - 2 * x)


def mix(a: float, b: float, amount: float) -> float:
    return a + (b - a) * amount


def script_for_char(char: str) -> str | None:
    name = unicodedata.name(char, "")
    if "BENGALI" in name:
        return "Beng"
    if "LATIN" in name or (char.isascii() and char.isalpha()):
        return "Latn"
    return None


def script_runs(text: str) -> list[tuple[str, str]]:
    """Split mixed Bangla/Latin text so HarfBuzz shapes each script correctly."""
    runs: list[tuple[str, str]] = []
    active_script: str | None = None
    active_text = ""
    prefix = ""
    for char in text:
        script = script_for_char(char)
        if script is None:
            if active_script is None:
                prefix += char
            else:
                active_text += char
        elif active_script is None:
            active_script = script
            active_text = prefix + char
            prefix = ""
        elif script == active_script:
            active_text += char
        else:
            runs.append((active_script, active_text))
            active_script, active_text = script, char
    if active_script is not None:
        runs.append((active_script, active_text))
    elif prefix:
        runs.append(("Latn", prefix))
    return runs


@lru_cache(maxsize=48)
def ft_face(size: int) -> freetype.Face:
    face = freetype.Face(str(FONT_PATH))
    face.set_pixel_sizes(0, max(10, int(size)))
    return face


@lru_cache(maxsize=48)
def hb_font(size: int) -> hb.Font:
    shaped_font = hb.Font(HB_FACE)
    hb.ot_font_set_funcs(shaped_font)
    shaped_font.scale = (int(size) * 64, int(size) * 64)
    shaped_font.ppem = (int(size), int(size))
    return shaped_font


@lru_cache(maxsize=512)
def shape_run(text: str, script: str, size: int) -> tuple[Image.Image, float]:
    """Rasterize a shaped script run with HarfBuzz + FreeType, even without Pillow RAQM."""
    if not text:
        return Image.new("L", (2 * TEXT_PAD, 1), 0), 0.0
    face = ft_face(size)
    hb_buffer = hb.Buffer()
    hb_buffer.add_str(text)
    hb_buffer.direction = "ltr"
    hb_buffer.script = script
    hb_buffer.language = "bn" if script == "Beng" else "en"
    hb.shape(hb_font(size), hb_buffer)

    advance = sum(position.x_advance for position in hb_buffer.glyph_positions) / 64.0
    ascender = face.size.ascender / 64.0
    descender = -face.size.descender / 64.0
    width = max(2 * TEXT_PAD + 1, int(math.ceil(advance)) + 2 * TEXT_PAD + 2)
    height = max(1, int(math.ceil(ascender + descender)) + 2 * TEXT_PAD)
    baseline = TEXT_PAD + ascender
    mask_array = np.zeros((height, width), dtype=np.uint8)
    pen_x = 0

    for info, position in zip(hb_buffer.glyph_infos, hb_buffer.glyph_positions):
        face.load_glyph(info.codepoint, freetype.FT_LOAD_DEFAULT)
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)
        bitmap = face.glyph.bitmap
        if bitmap.width and bitmap.rows:
            pitch = abs(bitmap.pitch)
            glyph_pixels = np.frombuffer(bytes(bitmap.buffer), dtype=np.uint8).reshape(bitmap.rows, pitch)[:, : bitmap.width]
            glyph_x = round((pen_x + position.x_offset) / 64.0) + TEXT_PAD + face.glyph.bitmap_left
            glyph_y = round(baseline - position.y_offset / 64.0 - face.glyph.bitmap_top)
            x0, y0 = max(0, glyph_x), max(0, glyph_y)
            x1, y1 = min(width, glyph_x + bitmap.width), min(height, glyph_y + bitmap.rows)
            if x1 > x0 and y1 > y0:
                source = glyph_pixels[y0 - glyph_y : y1 - glyph_y, x0 - glyph_x : x1 - glyph_x]
                mask_array[y0:y1, x0:x1] = np.maximum(mask_array[y0:y1, x0:x1], source)
        pen_x += position.x_advance

    return Image.fromarray(mask_array, mode="L"), advance


@lru_cache(maxsize=2048)
def shaped_line(text: str, size: int) -> tuple[tuple[tuple[Image.Image, float], ...], float]:
    parts = tuple(shape_run(run, script, size) for script, run in script_runs(text))
    return parts, sum(advance for _mask, advance in parts)


def center_text(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    text: str,
    size: int,
    fill: str,
    max_width: int | None = None,
    stroke_width: int = 0,
    stroke_fill: str = NAVY,
) -> None:
    size = int(size)
    parts, total_width = shaped_line(text, size)
    while max_width is not None and total_width > max_width and size > 14:
        size -= 1
        parts, total_width = shaped_line(text, size)
    pen_x = center[0] - total_width / 2
    for mask, advance in parts:
        top = center[1] - mask.height / 2
        draw.bitmap((round(pen_x - TEXT_PAD), round(top)), mask, fill=fill)
        pen_x += advance


def left_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    fill: str,
    anchor: str = "lm",
) -> None:
    parts, _total_width = shaped_line(text, int(size))
    pen_x = xy[0]
    for mask, advance in parts:
        top = xy[1] - mask.height / 2 if anchor == "lm" else xy[1]
        draw.bitmap((round(pen_x - TEXT_PAD), round(top)), mask, fill=fill)
        pen_x += advance


def rounded(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: int,
    fill: str,
    outline: str | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def make_background() -> Image.Image:
    top = np.array([15, 25, 47], dtype=np.float32)
    bottom = np.array([8, 13, 27], dtype=np.float32)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1 - y) + bottom[None, None, :] * y
    grad = np.repeat(grad, W, axis=1).astype(np.uint8)
    base = Image.fromarray(grad, "RGB").convert("RGBA")

    glows = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glows)
    glow_draw.ellipse((-190, -120, 390, 470), fill=(37, 198, 199, 54))
    glow_draw.ellipse((410, 650, 930, 1230), fill=(255, 155, 64, 31))
    glows = glows.filter(ImageFilter.GaussianBlur(105))
    base = Image.alpha_composite(base, glows)

    # Very subtle guide-lines give the flat 2D scene some depth without busy texture.
    guides = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    guide_draw = ImageDraw.Draw(guides)
    for x in range(34, W, 72):
        guide_draw.line((x, 0, x, H), fill=(115, 146, 185, 8), width=1)
    for yy in range(40, H, 82):
        guide_draw.line((0, yy, W, yy), fill=(115, 146, 185, 7), width=1)
    return Image.alpha_composite(base, guides).convert("RGB")


BACKGROUND = make_background()


def draw_spark(draw: ImageDraw.ImageDraw, x: int, y: int, r: int, color: str, alpha: int = 255) -> None:
    # Small four-point gleam, used only as a short accent on the copy change.
    points = [
        (x, y - r), (x + r * 0.22, y - r * 0.22), (x + r, y),
        (x + r * 0.22, y + r * 0.22), (x, y + r),
        (x - r * 0.22, y + r * 0.22), (x - r, y), (x - r * 0.22, y - r * 0.22),
    ]
    draw.polygon(points, fill=color)


def draw_mug(draw: ImageDraw.ImageDraw, cx: int, cy: int, scale: float = 1.0) -> None:
    """Simple original vector mug illustration; no stock/photo dependency."""
    s = scale
    draw.ellipse((cx - 128*s, cy - 132*s, cx + 128*s, cy + 132*s), fill="#243754")
    # Handle behind the cup.
    draw.ellipse((cx + 65*s, cy - 42*s, cx + 150*s, cy + 62*s), outline="#EFBF76", width=max(4, int(15*s)))
    draw.ellipse((cx + 83*s, cy - 22*s, cx + 130*s, cy + 43*s), fill="#243754")
    # Cup body.
    rounded(draw, (cx - 90*s, cy - 68*s, cx + 94*s, cy + 82*s), int(25*s), "#F3E9D8", outline="#E9C79B", width=max(2, int(4*s)))
    draw.ellipse((cx - 90*s, cy - 78*s, cx + 94*s, cy - 35*s), fill="#FFCF8D", outline="#F3E9D8", width=max(2, int(4*s)))
    draw.arc((cx - 58*s, cy - 69*s, cx + 60*s, cy - 37*s), start=190, end=350, fill="#7E5634", width=max(2, int(5*s)))
    # Steam curls.
    for dx, lift in [(-36, 0), (10, 16), (48, -3)]:
        pts = [
            (cx + dx*s, cy - 103*s),
            (cx + (dx - 12)*s, cy - 121*s),
            (cx + (dx + 9)*s, cy - 138*s),
        ]
        draw.line(pts, fill="#D8F9F5", width=max(2, int(5*s)), joint="curve")
    draw_spark(draw, int(cx - 150*s), int(cy - 75*s), max(4, int(11*s)), AMBER)
    draw_spark(draw, int(cx + 156*s), int(cy + 98*s), max(4, int(8*s)), CYAN)


def draw_hook(draw: ImageDraw.ImageDraw, t: float) -> None:
    enter = ease_out(t / 0.23)
    title_y = int(mix(194, 175, enter))
    center_text(draw, (W // 2, title_y), "‘DM করুন’—এরপর?", 68, WHITE, max_width=644)
    center_text(draw, (W // 2, title_y + 82), "ক্রেতা কী লিখবে?", 48, MUTED, max_width=620)

    # The vague instruction flips into the useful copy in the first second.
    x0, y0, x1, y1 = 64, 580, 656, 765
    swap = ease_in_out((t - 0.40) / 0.42)
    old_rgb = (103, 41, 57)
    new_rgb = (66, 230, 210)
    button_rgb = tuple(round(mix(a, b, swap)) for a, b in zip(old_rgb, new_rgb))
    button_color = "#%02X%02X%02X" % button_rgb
    rounded(draw, (x0, y0, x1, y1), 34, button_color, outline="#FFFFFF" if swap < 0.1 else CYAN, width=3)

    if swap < 0.50:
        center_text(draw, (W // 2, 672), "DM করুন", 61, WHITE, max_width=540)
    else:
        center_text(draw, (W // 2, 635), "দাম জানতে", 43, CYAN_DARK, max_width=540)
        center_text(draw, (W // 2, 704), "‘দাম’ লিখুন", 47, CYAN_DARK, max_width=540)
        spark_alpha = clamp((t - 0.62) / 0.3)
        if spark_alpha > 0:
            draw_spark(draw, 610, 565, 18, AMBER)
            draw_spark(draw, 108, 792, 12, CYAN)

    # The question bubble is visible first, then gets pushed aside by the specific action.
    bubble_alpha = 1 - ease_in_out((t - 0.68) / 0.35)
    if bubble_alpha > 0.08:
        bubble_x = int(mix(500, 605, ease_out((t - 0.6) / 0.4)))
        rounded(draw, (bubble_x - 105, 472, bubble_x + 105, 535), 29, "#F7F8FC")
        draw.polygon([(bubble_x - 8, 532), (bubble_x + 10, 532), (bubble_x + 5, 548)], fill="#F7F8FC")
        center_text(draw, (bubble_x, 504), "কী লিখব?", 31, NAVY, max_width=194)


def draw_post_card(draw: ImageDraw.ImageDraw, y_shift: int = 0, good: bool = False, progress: float = 1.0, show_question: bool = False) -> None:
    x, y, width, height = 60, 308 + y_shift, 600, 670
    # Clean card; darker than the hook so the copy-change is the bright accent.
    rounded(draw, (x, y, x + width, y + height), 34, PANEL, outline="#31415B", width=3)

    # Example marker stays visible so the illustrative product is not mistaken for a real result.
    rounded(draw, (x + 28, y + 21, x + 163, y + 68), 20, "#3A2C25", outline="#725033", width=2)
    center_text(draw, (x + 95, y + 45), "উদাহরণ", 26, AMBER, max_width=118)
    left_text(draw, (x + 188, y + 45), "দোকানের পোস্ট", 28, WHITE)
    draw.ellipse((x + width - 78, y + 31, x + width - 52, y + 57), fill="#52617A")
    draw.ellipse((x + width - 68, y + 35, x + width - 62, y + 41), fill=WHITE)
    draw.ellipse((x + width - 68, y + 47, x + width - 62, y + 53), fill=WHITE)

    # Product image area and small illustrated mug.
    image_box = (x + 22, y + 88, x + width - 22, y + 374)
    rounded(draw, image_box, 26, PANEL_2)
    draw_mug(draw, x + width // 2, y + 240, 0.84)
    center_text(draw, (x + width // 2, y + 413), "নতুন মগ", 39, WHITE, max_width=500)
    center_text(draw, (x + width // 2, y + 460), "একটি নমুনা পোস্ট", 25, MUTED, max_width=490)

    button_box = (x + 31, y + 510, x + width - 31, y + 620)
    if good:
        reveal = ease_out(progress / 0.17)
        if progress < 0.025:
            # Hold the vague copy for one beat before the rewrite begins.
            rounded(draw, button_box, 26, "#392534", outline=CORAL, width=3)
            center_text(draw, (x + width // 2, y + 565), "DM করুন", 39, WHITE, max_width=500)
        else:
            reveal_right = button_box[0] + 24 + (button_box[2] - button_box[0] - 24) * reveal
            rounded(draw, (button_box[0], button_box[1], reveal_right, button_box[3]), 26, CYAN, outline="#A9FFF4", width=2)
            if reveal > 0.90:
                center_text(draw, (x + width // 2, y + 540), "দাম জানতে", 33, CYAN_DARK, max_width=500)
                center_text(draw, (x + width // 2, y + 585), "‘দাম’ লিখুন", 37, CYAN_DARK, max_width=500)
        if progress > 0.63:
            # One requested message; deliberately no purchase/sale result is shown.
            msg_p = ease_out((progress - 0.63) / 0.25)
            cx = x + width - 118
            cy = y + 649 - 44 * msg_p
            draw.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=AMBER)
            draw.line((cx - 11, cy, cx - 3, cy + 8, cx + 13, cy - 11), fill=NAVY, width=5, joint="curve")
    else:
        rounded(draw, button_box, 26, "#392534", outline=CORAL, width=3)
        center_text(draw, (x + width // 2, y + 565), "DM করুন", 39, WHITE, max_width=500)

    if show_question:
        bob = math.sin(progress * math.pi * 4) * 4
        bx, by = x + 372, y + 625 + bob
        rounded(draw, (bx - 103, by - 34, bx + 105, by + 32), 24, "#F7F8FC")
        draw.polygon([(bx + 72, by + 27), (bx + 91, by + 28), (bx + 84, by + 44)], fill="#F7F8FC")
        center_text(draw, (bx, by), "কী লিখব?", 30, NAVY, max_width=190)


def draw_confusion_scene(draw: ImageDraw.ImageDraw, t: float) -> None:
    p = clamp((t - 1.6) / (3.5 - 1.6))
    offset = int(34 * (1 - ease_out(p / 0.22)))
    center_text(draw, (W // 2, 211 + offset), "ক্রেতার মনে প্রশ্ন", 43, WHITE, max_width=620)
    center_text(draw, (W // 2, 263 + offset), "‘DM করুন’—এরপর কী?", 35, MUTED, max_width=625)
    draw_post_card(draw, y_shift=offset, good=False, progress=p, show_question=True)
    # Cursor pauses rather than tapping immediately: the uncertainty is the story beat.
    cx = int(mix(590, 510, ease_out(p / 0.8)))
    cy = int(mix(836, 875, ease_out(p / 0.8)))
    draw.polygon([(cx, cy), (cx + 12, cy + 34), (cx + 21, cy + 20), (cx + 34, cy + 20)], fill=WHITE, outline=NAVY)


def draw_fix_scene(draw: ImageDraw.ImageDraw, t: float) -> None:
    p = clamp((t - 3.5) / (6.2 - 3.5))
    offset = int(22 * (1 - ease_out(p / 0.18)))
    center_text(draw, (W // 2, 211 + offset), "পরের কাজটা স্পষ্ট করুন", 43, WHITE, max_width=650)
    center_text(draw, (W // 2, 263 + offset), "একটি নির্দিষ্ট নির্দেশ", 32, MUTED, max_width=620)
    # Hold the old wording briefly, then wipe in the specific instruction.
    draw_post_card(draw, y_shift=offset, good=True, progress=p, show_question=False)
    # Tap pulse on the single instruction.
    pulse = math.sin(clamp((p - 0.45) / 0.44) * math.pi)
    if pulse > 0:
        draw.ellipse((560 - 18*pulse, 824 - 18*pulse, 600 + 18*pulse, 864 + 18*pulse), outline=AMBER, width=4)
        draw_spark(draw, 600, 790, int(8 + 6*pulse), AMBER)


def draw_flow_scene(draw: ImageDraw.ImageDraw, t: float) -> None:
    p = clamp((t - 6.2) / (8.2 - 6.2))
    enter = ease_out(p / 0.26)
    center_text(draw, (W // 2, 235), "একটা স্পষ্ট কাজ।", 55, WHITE, max_width=640)
    center_text(draw, (W // 2, 310), "একটাই পরের ধাপ।", 48, CYAN, max_width=640)

    # Two nodes only: the CTA names the next action, the message shows what that action is.
    y0 = int(mix(715, 630, enter))
    rounded(draw, (58, y0 - 118, 277, y0 + 118), 31, PANEL, outline="#34445F", width=3)
    center_text(draw, (167, y0 - 63), "পোস্ট", 34, MUTED, max_width=180)
    rounded(draw, (80, y0 - 12, 255, y0 + 65), 22, "#392534", outline=CORAL, width=2)
    center_text(draw, (167, y0 + 27), "DM করুন", 29, WHITE, max_width=160)

    arrow_progress = ease_out((p - 0.12) / 0.44)
    if arrow_progress > 0:
        x_start, x_end = 295, 414
        x_tip = int(mix(x_start, x_end, arrow_progress))
        draw.line((x_start, y0, x_tip, y0), fill=AMBER, width=8)
        if arrow_progress > 0.7:
            draw.polygon([(x_tip, y0), (x_tip - 24, y0 - 17), (x_tip - 24, y0 + 17)], fill=AMBER)

    rounded(draw, (443, y0 - 118, 662, y0 + 118), 31, PANEL, outline=CYAN, width=3)
    # Minimal chat mark and one example word.
    rounded(draw, (478, y0 - 48, 627, y0 + 32), 25, CYAN, outline="#A9FFF4", width=2)
    draw.polygon([(504, y0 + 28), (525, y0 + 28), (511, y0 + 49)], fill=CYAN)
    center_text(draw, (553, y0 - 8), "দাম", 42, CYAN_DARK, max_width=130)
    center_text(draw, (553, y0 + 72), "একটি মেসেজ", 25, MUTED, max_width=170)

    # Small label keeps the example grounded in copy, not a guaranteed outcome.
    rounded(draw, (184, y0 + 157, 536, y0 + 213), 26, "#18253A", outline=LINE, width=2)
    center_text(draw, (W // 2, y0 + 185), "CTA: পরের ধাপ", 28, WHITE, max_width=320)


def draw_question_scene(draw: ImageDraw.ImageDraw, t: float) -> None:
    p = clamp((t - 8.2) / (DURATION - 8.2))
    pulse = 1.0 + 0.015 * math.sin(p * math.pi * 3)
    size = int(73 * pulse)
    center_text(draw, (W // 2, 405), "তোমার পোস্টের", size, WHITE, max_width=650)
    center_text(draw, (W // 2, 505), "CTA কী?", int(size * 1.08), CYAN, max_width=640)

    # A single answer bubble and a blinking caret create a quiet hold for the final question.
    rounded(draw, (94, 665, 626, 825), 34, PANEL, outline="#33445F", width=3)
    draw.ellipse((133, 716, 180, 763), fill=CYAN)
    center_text(draw, (156, 739), "?", 32, CYAN_DARK)
    left_text(draw, (205, 742), "তোমার CTA লিখো", 36, MUTED)
    if int(t * 2.2) % 2 == 0:
        draw.rounded_rectangle((503, 718, 510, 766), radius=3, fill=AMBER)
    # Gentle dots, not a second instruction or CTA.
    for index in range(3):
        lift = 7 * math.sin((t - 8.2) * 4 + index * 0.75)
        draw.ellipse((306 + index * 38, 904 - lift, 321 + index * 38, 919 - lift), fill=CYAN if index == 1 else "#70819B")


def subtitle_for_time(t: float) -> str:
    if t < 1.6:
        return "‘DM করুন’—এরপর কী?"
    if t < 3.5:
        return "ক্রেতা বুঝবে—কী লিখবে?"
    if t < 6.2:
        return "দাম জানতে, ‘দাম’ লিখুন।"
    if t < 8.2:
        return "একটা স্পষ্ট কাজ, একটাই পরের ধাপ।"
    return "তোমার পোস্টের CTA কী?"


def draw_subtitle(draw: ImageDraw.ImageDraw, t: float) -> None:
    text = subtitle_for_time(t)
    rounded(draw, (38, 1034, 682, 1167), 27, "#111B2E", outline="#31415A", width=2)
    # Some lines are long; fit them inside the phone-safe width rather than wrapping unexpectedly.
    center_text(draw, (W // 2, 1100), text, 38, WHITE, max_width=598)


def draw_progress(draw: ImageDraw.ImageDraw, t: float) -> None:
    left, right, y = 54, 666, 1208
    rounded(draw, (left, y, right, y + 7), 4, "#233149")
    end_x = int(mix(left + 4, right - 4, clamp(t / DURATION)))
    rounded(draw, (left, y, max(left + 6, end_x), y + 7), 4, CYAN)


def render_frame(t: float) -> np.ndarray:
    t = min(max(t, 0.0), DURATION - 1 / FPS)
    frame = BACKGROUND.copy()
    draw = ImageDraw.Draw(frame)

    if t < 1.6:
        draw_hook(draw, t)
    elif t < 3.5:
        draw_confusion_scene(draw, t)
    elif t < 6.2:
        draw_fix_scene(draw, t)
    elif t < 8.2:
        draw_flow_scene(draw, t)
    else:
        draw_question_scene(draw, t)

    draw_subtitle(draw, t)
    draw_progress(draw, t)
    return np.asarray(frame, dtype=np.uint8)


def render_video(output: Path) -> None:
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Bangla font not found: {FONT_PATH}")

    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-an", "-vf", f"scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(FRAMES):
            frame = render_frame(index / FPS)
            process.stdin.write(frame.tobytes())
            if index % (FPS * 2) == 0:
                print(f"Rendered {index + 1}/{FRAMES} frames", file=sys.stderr)
        process.stdin.close()
        error_text = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        return_code = process.wait()
    except BrokenPipeError:
        error_text = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        process.wait()
        raise RuntimeError(f"FFmpeg stopped while encoding:\n{error_text}")
    if return_code != 0:
        raise RuntimeError(f"FFmpeg exited with {return_code}:\n{error_text}")
    print(f"Saved {output} ({output.stat().st_size:,} bytes; silent preview)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "cta-clarity-preview.mp4")
    args = parser.parse_args()
    render_video(args.output.resolve())


if __name__ == "__main__":
    main()

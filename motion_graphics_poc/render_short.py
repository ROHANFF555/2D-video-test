#!/usr/bin/env python3
"""Render a 13-second Bengali 2D marketing Short. Original vector-style art and music.

Usage:
  python render_short.py --output ../outputs/teaser_no_voice.mp4
  python render_short.py --voice /path/to/recording.wav --output ../outputs/final.mp4

The draft renders at 720x1280 / 30 fps to keep memory use low. Text is shaped with
HarfBuzz and rasterized glyph-by-glyph through FreeType so Bengali conjuncts stay joined.
"""
from __future__ import annotations
import argparse
import math
import os
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path

import freetype
import imageio_ffmpeg
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
FONT_PATH = ROOT / "assets" / "NotoSansBengali.ttf"
W, H, FPS, DURATION = 720, 1280, 30, 13.0
FRAMES = round(FPS * DURATION)
BG = (7, 15, 28)
PANEL = (15, 29, 48)
PANEL2 = (19, 39, 59)
WHITE = (245, 248, 255)
MUTED = (158, 179, 198)
LIME = (213, 255, 81)
CYAN = (74, 224, 229)
CORAL = (255, 122, 103)
PURPLE = (168, 135, 255)

# YouTube Shorts safe area at 720x1280. The player UI covers roughly the top 10%, the
# bottom 20-25% (title, channel name) and the right 12-15% (like/comment/share buttons),
# so every scene keeps its text and cards inside these bounds.
SAFE_L, SAFE_R, SAFE_T, SAFE_B = 60, 612, 128, 960
CONTENT_L, CONTENT_R = 108, SAFE_R   # centred 504 px column: x 108..612
CONTENT_W = CONTENT_R - CONTENT_L
CAPTION_SIZE = 32
CAPTION_Y = 850                     # caption box spans y 836..948, inside the safe area

def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def pop(x):
    x = clamp(x)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def arrow_bitmap(size):
    """A drawn right-arrow used in place of U+2192.

    The bundled Noto Sans Bengali font has no glyph for "→" (glyph index 0), so the
    character would otherwise render as a missing-glyph box.
    """
    w = max(14, int(size * 0.92))
    h = max(10, int(size * 0.62))
    stroke = max(2, int(size * 0.09))
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    mid = h // 2
    d.line((0, mid, w - h + 1, mid), fill=255, width=stroke)
    d.polygon([(w - h, 0), (w - 1, mid), (w - h, h - 1)], fill=255)
    return img


def _script_runs(text):
    """Split text into (run, script) pairs so Latin and Bengali are shaped with their own script.

    HarfBuzz guesses the script from the first strong character, so a line that starts with
    Latin ("AI-কে ...") was shaped as Latin and lost Bengali conjuncts and vowel reordering
    ("পোস্ট" showed a visible hasanta, "তৈরি" had the i-kar on the wrong side).
    """
    runs = []
    for ch in text:
        if "\u0980" <= ch <= "\u09ff":
            script = "Beng"
        elif ch.isascii() and ch.isalpha():
            script = "Latn"
        else:
            script = runs[-1][1] if runs else "Beng"   # spaces, digits and punctuation stay with the run
        if runs and runs[-1][1] == script:
            runs[-1][0].append(ch)
        else:
            runs.append([[ch], script])
    return [("".join(chars), script) for chars, script in runs]


class FontFace:
    """One font file: HarfBuzz shapes the text (glyph ids and positions), FreeType draws the glyphs.

    Bengali needs real shaping (conjuncts, vowel reordering), so the glyphs are rasterised one by one
    from the ids HarfBuzz returns instead of being drawn with ImageDraw.text.
    """

    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.hb_face = hb.Face(hb.Blob(data), 0)
        self.upem = self.hb_face.upem
        self.hb_font = hb.Font(self.hb_face)
        self.hb_font.scale = (self.upem, self.upem)
        self.ft_face = freetype.Face(str(self.path))

    def shape_run(self, text, size, baseline, pen_x, scale):
        """Shape text one script run at a time; return (glyph_records, pen_x, min_x, max_x, min_y, max_y)."""
        glyph_records = []
        min_x = max_x = min_y = max_y = None
        for run, script in _script_runs(text):
            buf = hb.Buffer()
            buf.add_str(run)
            buf.guess_segment_properties()
            buf.script = script
            hb.shape(self.hb_font, buf)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                self.ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL)
                g = self.ft_face.glyph
                bm = g.bitmap
                if bm.width and bm.rows:
                    raw = bytes(bm.buffer)
                    pitch = bm.pitch
                    # FreeType grayscale glyphs are normally 8-bit, one byte per pixel.
                    glyph = Image.frombytes("L", (bm.width, bm.rows), raw, "raw", "L", pitch, 1)
                    gx = pen_x + pos.x_offset * scale + g.bitmap_left
                    gy = baseline - pos.y_offset * scale - g.bitmap_top
                    gx, gy = int(round(gx)), int(round(gy))
                    glyph_records.append((glyph, gx, gy))
                    min_x = gx if min_x is None else min(min_x, gx)
                    max_x = gx + bm.width if max_x is None else max(max_x, gx + bm.width)
                    min_y = gy if min_y is None else min(min_y, gy)
                    max_y = gy + bm.rows if max_y is None else max(max_y, gy + bm.rows)
                pen_x += pos.x_advance * scale
        return glyph_records, pen_x, min_x, max_x, min_y, max_y

    def mask(self, text, size, top=0.0, bottom=0.0):
        """A shaped grayscale mask. Lines are separated by "\\n". Any "→" in the text is drawn as a
        vector arrow because the fonts have no glyph for it.

        `top` and `bottom` add that many em of empty rows above the first line and below the last one,
        for fonts whose glyphs reach beyond the line box (Anek Bangla: its vowel signs rise above it
        and its descending signs go below it). The glyph positions do not change, so with the default
        0 the result is the plain line box.
        """
        return self.mask_lines([[(line, self)] for line in text.split("\n")], size, top, bottom)

    def mask_lines(self, lines, size, top=0.0, bottom=0.0):
        """The same mask for lines that are each a list of (text, face) runs set one after the other
        on the line (type_bn.py sets the digits of a line in a heavier face this way)."""
        lift = int(top * size)
        line_records = []
        widest, total_height = 0, 0
        for runs in lines:
            baseline = total_height + int(size * 0.94)
            glyph_records = []
            min_x, max_x = 0, 0
            min_y, max_y = total_height, total_height + int(size * 1.35)
            pen_x = 0.0
            for text, face in runs:
                face.ft_face.set_pixel_sizes(0, size)
                scale = size / face.upem
                for i, run in enumerate(text.split("→")):
                    if i:
                        arrow = arrow_bitmap(size)
                        side = max(4, int(size * 0.16))
                        ax = int(round(pen_x)) + side
                        ay = baseline - int(size * 0.33) - arrow.height // 2
                        glyph_records.append((arrow, ax, ay))
                        min_x, max_x = min(min_x, ax), max(max_x, ax + arrow.width)
                        min_y, max_y = min(min_y, ay), max(max_y, ay + arrow.height)
                        pen_x += side * 2 + arrow.width
                    if not run:
                        continue
                    recs, pen_x, a, b, c, e = face.shape_run(run, size, baseline, pen_x, scale)
                    glyph_records.extend(recs)
                    if recs:
                        min_x, max_x = min(min_x, a), max(max_x, b)
                        min_y, max_y = min(min_y, c), max(max_y, e)
            advance = int(round(pen_x))
            max_x = max(max_x, advance)
            line_records.append((glyph_records, advance, min_x, max_x, min_y, max_y))
            widest = max(widest, int(math.ceil(max_x - min_x)))
            total_height += int(size * 1.32)
        total_height += int(bottom * size) + lift      # the rows above the first line count too
        # The glyphs are added together on one canvas (and clipped at 255), not pasted one over the
        # other. Pasting blends an anti-aliased edge with what is already there, so where two glyphs
        # meet - the Bengali headline stroke runs across every letter - the shared pixel came out
        # darker than either glyph and showed as a thin cut through the letters (eleventh review).
        # Adding is exact where two edges meet and harmless where glyphs overlap.
        width, height = max(1, widest + 4), max(1, total_height)
        canvas = np.zeros((height, width), dtype=np.uint16)
        for glyph_records, advance, min_x, max_x, min_y, max_y in line_records:
            line_width = max_x - min_x
            xoff = int(round((widest - line_width) / 2 - min_x + 2))
            for glyph, gx, gy in glyph_records:
                # `gy` already carries the line's vertical offset through `baseline`;
                # adding a second per-line offset here used to push line 2+ off the mask.
                # `lift` moves the line DOWN by the extra rows above it. Subtracting it moved the
                # text up instead, so every line with a vowel sign above the headline stroke lost
                # the top of that sign at the edge of the canvas and the letters looked cut across
                # (eleventh and twelfth reviews).
                x0, y0 = xoff + gx, gy + lift
                sx0, sy0 = max(0, -x0), max(0, -y0)
                sx1, sy1 = min(glyph.width, width - x0), min(glyph.height, height - y0)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                canvas[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] += np.asarray(glyph)[sy0:sy1, sx0:sx1]
        return Image.fromarray(np.minimum(canvas, 255).astype(np.uint8), "L")


FONT = FontFace(FONT_PATH)


@lru_cache(maxsize=1024)
def shaped_mask(text: str, size: int):
    """Return a shaped grayscale mask using HarfBuzz glyph IDs + FreeType bitmaps."""
    return FONT.mask(text, size)


def measure(text, size):
    return shaped_mask(text, size).size


def text_fit(text, max_width, size, minimum=20):
    while size > minimum and measure(text, size)[0] > max_width:
        size -= 1
    return size


def draw_text(img, text, center, y, size, color=WHITE, max_width=660, shadow=False):
    size = text_fit(text, max_width, size)
    mask = shaped_mask(text, size)
    x = int(center - mask.width / 2)
    if shadow:
        glow = mask.filter(ImageFilter.GaussianBlur(max(2, size // 14)))
        tint = Image.new("RGBA", mask.size, (0, 0, 0, 175))
        img.paste(tint, (x + 1, y + 6), glow)
    img.paste(Image.new("RGBA", mask.size, color + (255,)), (x, int(y)), mask)
    return mask.size


def rounded(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def card(img, box, fill=PANEL, stroke=(42, 62, 82), radius=27, width=2):
    d = ImageDraw.Draw(img)
    rounded(d, box, radius, fill, stroke, width)


def add_glow(img, xy, radius, color, alpha=42):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x, y = xy
    d.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(radius * 0.72))
    img.alpha_composite(layer)


def notebook_icon(draw, cx, cy, scale=1.0, color=LIME):
    w, h = int(102*scale), int(120*scale)
    x, y = cx-w//2, cy-h//2
    draw.rounded_rectangle((x+12, y+4, x+w, y+h), radius=int(13*scale), fill=(25,48,62), outline=color, width=max(2,int(4*scale)))
    draw.rounded_rectangle((x, y, x+w-12, y+h-8), radius=int(13*scale), fill=(20,39,56), outline=color, width=max(2,int(4*scale)))
    draw.line((x+23*scale,y+39*scale,x+w-23*scale,y+39*scale), fill=CYAN, width=max(2,int(3*scale)))
    draw.line((x+23*scale,y+60*scale,x+w-23*scale,y+60*scale), fill=(109,141,164), width=max(2,int(3*scale)))
    draw.line((x+23*scale,y+81*scale,x+w-36*scale,y+81*scale), fill=(109,141,164), width=max(2,int(3*scale)))
    for yy in (25, 52, 79, 106):
        draw.ellipse((x-5*scale,y+yy*scale,x+4*scale,y+(yy+9)*scale), fill=BG, outline=color, width=2)


def tiny_icon(draw, kind, cx, cy, color, s=1.0):
    if kind == "gift":
        x,y=cx-26*s,cy-24*s
        draw.rounded_rectangle((x,y+10*s,x+52*s,y+48*s),radius=6*s,outline=color,width=max(2,int(4*s)))
        draw.rectangle((cx-3*s,y+9*s,cx+3*s,y+48*s),fill=color)
        draw.arc((cx-20*s,y-12*s,cx+2*s,y+13*s),180,355,fill=color,width=max(2,int(4*s)))
        draw.arc((cx-2*s,y-12*s,cx+20*s,y+13*s),185,360,fill=color,width=max(2,int(4*s)))
    elif kind == "write":
        draw.rounded_rectangle((cx-21*s,cy-29*s,cx+20*s,cy+30*s),radius=6*s,outline=color,width=max(2,int(4*s)))
        for yy in (-12,1,14): draw.line((cx-11*s,cy+yy*s,cx+10*s,cy+yy*s),fill=color,width=max(2,int(3*s)))
        draw.line((cx+8*s,cy-24*s,cx+24*s,cy-40*s),fill=WHITE,width=max(2,int(4*s)))
    else:
        draw.rounded_rectangle((cx-28*s,cy-26*s,cx+28*s,cy+27*s),radius=7*s,outline=color,width=max(2,int(4*s)))
        for yy in (-12,1,14):
            draw.rounded_rectangle((cx-18*s,cy+(yy-3)*s,cx-11*s,cy+(yy+4)*s),radius=2*s,fill=color)
            draw.line((cx-3*s,cy+yy*s,cx+17*s,cy+yy*s),fill=WHITE,width=max(2,int(3*s)))


def draw_background(t):
    # A calm dark gradient with a subtle moving scanline/dot field.
    arr = np.empty((H, W, 3), dtype=np.uint8)
    top = np.array((9, 20, 35), dtype=float)
    bottom = np.array((5, 11, 22), dtype=float)
    for y in range(H):
        f = y / (H-1)
        arr[y, :, :] = (top * (1-f) + bottom * f).astype(np.uint8)
    img = Image.fromarray(arr, "RGB").convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    offset = int((t * 22) % 56)
    for y in range(120 + offset, H, 56):
        for x in range(26, W, 56):
            d.ellipse((x-1,y-1,x+1,y+1), fill=(113,152,178,30))
    # Soft self-drawn orbital rings at the top for depth. They stay above y=190 so the
    # ring never crosses the headline text of any scene.
    d.arc((85,-290,635,190), 5, 174, fill=(74,224,229,34), width=2)
    d.arc((140,-125,580,320), 190, 350, fill=(213,255,81,26), width=2)
    return img


def top_label(img, text="ফ্রি AI কপি ডেমো"):
    d=ImageDraw.Draw(img)
    rounded(d,(224,132,496,185),25,(18,37,53,255),(46,77,91,255),2)
    draw_text(img,text,360,142,25,CYAN,260)


def scene_hook(img, t):
    d=ImageDraw.Draw(img)
    pulse=1+0.025*math.sin(t*14)
    add_glow(img,(360,602),188,LIME,27)
    top_label(img)
    # Dynamically draw three mini asset tiles visible immediately: payoff preview.
    for i,(x,c,kind) in enumerate([(210,CYAN,"gift"),(360,LIME,"write"),(510,CORAL,"list")]):
        lift=math.sin(t*9+i*1.9)*5
        rounded(d,(x-62,538+lift,x+62,666+lift),26,(17,37,53,245),c,3)
        tiny_icon(d,kind,x,602+lift,c,0.85)
    draw_text(img,"১ পণ্য",360,318,int(72*pulse),WHITE,CONTENT_W,True)
    draw_text(img,"ফ্রি AI → ৩টি হুক?",360,418,int(46*pulse),LIME,CONTENT_W,True)
    # arrows connect one product to three distinct audience cards
    d.line((360,488,360,510),fill=LIME,width=4)
    d.polygon([(350,504),(370,504),(360,516)],fill=LIME)
    for i in range(12):
        ang=t*1.4+i*math.tau/12
        r=172
        x=360+math.cos(ang)*r; y=602+math.sin(ang)*r*0.58
        d.ellipse((x-3,y-3,x+3,y+3),fill=(LIME if i%3==0 else CYAN)+(150,))


def scene_prompt(img, t):
    d=ImageDraw.Draw(img)
    top_label(img)
    draw_text(img,"AI-কে এই প্রম্পট দিন",360,205,44,WHITE,CONTENT_W)
    card(img,(CONTENT_L,285,CONTENT_R,745),PANEL,(49,76,96),32,2)
    notebook_icon(d,360,385,1.0,LIME)
    rounded(d,(140,470,580,670),22,(8,19,32,255),(43,69,87,255),2)
    draw_text(img,"পণ্য: হাতে বানানো নোটবুক",360,486,30,CYAN,400)
    draw_text(img,"ক্রেতা: উপহার • লেখা • কাজ",360,536,29,WHITE,400)
    draw_text(img,"তিন ধরনের হুক লিখুন",360,586,28,LIME,400)
    # Blinking cursor and send arrow make the AI-prompt action unmistakable.
    if int(t*5)%2 == 0:
        d.rounded_rectangle((162,632,170,658),radius=3,fill=LIME)
    rounded(d,(478,690,592,738),22,(213,255,81,255),None)
    draw_text(img,"পাঠান →",535,699,24,BG,100)
    draw_text(img,"ফ্রি এআই চ্যাটে পণ্য + ক্রেতা লিখুন",360,770,28,MUTED,CONTENT_W)


def scene_examples(img, t):
    d=ImageDraw.Draw(img)
    top_label(img)
    draw_text(img,"AI-এর ৩টি হুকের খসড়া",360,200,40,WHITE,CONTENT_W)
    data=[
        ("উপহার", "নিজের হাতে বানানো,\nমন থেকে দেওয়া উপহার।", "gift", CYAN),
        ("ভাবনা লেখা", "ভাবনাগুলোকে রাখুন\nএক সুন্দর পাতায়।", "write", LIME),
        ("কাজের তালিকা", "আজকের কাজ, এক জায়গায়—\nচোখের সামনেই।", "list", CORAL),
    ]
    for i,(label,copy,kind,col) in enumerate(data):
        start=4.46+i*1.08
        a=smooth((t-start)/0.34)
        if t < start-0.08: continue
        y0=264+i*162 + int((1-a)*48)
        left=CONTENT_L + int((1-a)*120)
        card(img,(left,y0,left+CONTENT_W,y0+148),PANEL2,col,24,2)
        tiny_icon(d,kind,left+44,y0+74,col,0.72)
        rounded(d,(left+88,y0+16,left+264,y0+58),20,(24,46,62,255),None)
        draw_text(img,label,left+176,y0+19,24,col,170)
        draw_text(img,copy,left+284,y0+60,26,WHITE,390)
    if t>7.3:
        p=clamp((t-7.3)/0.5)
        rounded(d,(174,762,546,816),24,(213,255,81,int(245*p)),None)
        draw_text(img,"এক পণ্য → ৩টি হুক",360,772,25,BG,350)


def scene_payoff(img, t):
    d=ImageDraw.Draw(img)
    top_label(img)
    p=pop((t-8.45)/0.5)
    sc=0.90+0.10*p
    add_glow(img,(360,362),202,LIME,36)
    notebook_icon(d,360,362,1.2,LIME)
    draw_text(img,"একই পণ্য",360,462,int(52*sc),WHITE,CONTENT_W,True)
    draw_text(img,"এআই দিল তিনটি খসড়া হুক",360,537,int(40*sc),LIME,CONTENT_W,True)
    # count ticks build from one to three
    for i in range(3):
        col=[CYAN,LIME,CORAL][i]
        x=265+i*95
        d.rounded_rectangle((x-28,622,x+28,678),radius=16,fill=col if t>8.55+i*0.24 else (30,45,59),outline=col,width=2)
        if t>8.55+i*0.24:
            draw_text(img,"১২৩"[i],x,628,32,BG,44)
    draw_text(img,"উপহার  •  ভাবনা  •  কাজ",360,704,28,MUTED,CONTENT_W)


def scene_cta(img, t):
    d=ImageDraw.Draw(img)
    top_label(img)
    # Cards fold back into the opening's three-tile motif for a gentle loop cue.
    notebook_icon(d,360,330,1.1,LIME)
    draw_text(img,"আপনার পণ্য কী?",360,425,48,WHITE,CONTENT_W,True)
    rounded(d,(176,515,544,597),31,(213,255,81,255),None)
    draw_text(img,"কমেন্টে বলুন",360,533,34,BG,340)
    # orbital dots drift toward the same three-card line from the opening.
    for i,(x,c) in enumerate([(210,CYAN),(360,LIME),(510,CORAL)]):
        y=665+math.sin(t*5+i*2)*5
        d.ellipse((x-18,y-18,x+18,y+18),fill=c)
        d.ellipse((x-33,y-33,x+33,y+33),outline=c+(125,),width=2)
    # The closing visual borrows the opening's exact headline so restart feels intentional.
    draw_text(img,"১ পণ্য → ৩ হুক?",360,730,28,MUTED,CONTENT_W)


def caption_for(t):
    cues=[
        (0.00,2.28,"এক পণ্য থেকে, তিনটি\nবিজ্ঞাপনের হুক!"),
        (2.28,4.42,"ফ্রি এআই চ্যাটে লিখুন:\nনোটবুক, তিন ক্রেতার ধরন।"),
        (4.42,8.45,"উপহার, লেখা, কাজ—\nপ্রতিটির জন্য আলাদা হুক।"),
        (8.45,10.72,"একই পণ্য, এআই দিল\nতিনটি খসড়া হুক।"),
        (10.72,12.55,"আপনার পণ্য কী?\nকমেন্টে বলুন।"),
    ]
    for a,b,s in cues:
        if a <= t < b: return s
    return ""


def draw_caption(img, text):
    if not text: return
    mask=shaped_mask(text,CAPTION_SIZE)
    x=(W-mask.width)//2
    y=CAPTION_Y
    d=ImageDraw.Draw(img)
    # Dark translucent backing makes the Bengali subtitle robust on any background.
    rounded(d,(x-22,y-14,x+mask.width+22,y+mask.height+14),22,(3,10,19,232),(59,81,99,200),2)
    draw_text(img,text,W//2,y,CAPTION_SIZE,WHITE,CONTENT_W)


# Scene cuts match the caption cues in caption_for() and the timeline in
# current_video_script_bn.md, so a caption never outlives its scene.
SCENE_CUTS = (2.28, 4.42, 8.45, 10.72, 12.55)


def make_frame(t):
    img=draw_background(t)
    if t < SCENE_CUTS[0]:
        scene_hook(img,t)
    elif t < SCENE_CUTS[1]:
        scene_prompt(img,t)
    elif t < SCENE_CUTS[2]:
        scene_examples(img,t)
    elif t < SCENE_CUTS[3]:
        scene_payoff(img,t)
    elif t < SCENE_CUTS[4]:
        scene_cta(img,t)
    else:
        # In the last 450 ms the CTA artwork folds back into the opening composition.
        # The last video frame is therefore almost identical to frame zero: an intentional soft loop.
        scene_hook(img,t-DURATION)
    draw_caption(img,caption_for(t))
    return img.convert("RGB")


def synth_music(path: Path):
    """Create original, royalty-free-by-creation soft upbeat electronic music."""
    sr=44100
    n=int(sr*DURATION)
    t=np.arange(n,dtype=np.float32)/sr
    bpm=120.0
    beat=60.0/bpm
    # Original C-major-ish pluck progression, kept intentionally beneath future VO.
    roots=[196.00,164.81,174.61,146.83]
    chord=[(1.0,1.0),(1.25,1.498),(1.5,1.782),(2.0,2.0)]
    sig=np.zeros(n,dtype=np.float32)
    eighth=beat/2
    for step,start in enumerate(np.arange(0,DURATION,eighth)):
        idx=int(start*sr); end=min(n,int((start+0.31)*sr)); length=end-idx
        if length<=0: continue
        tt=np.arange(length,dtype=np.float32)/sr
        bar=int(start//(beat*4))%len(roots)
        root=roots[bar]
        ratio=chord[step%len(chord)][step%2]
        f=root*ratio
        env=np.exp(-tt*8.5)
        bell=(np.sin(2*np.pi*f*tt)+0.35*np.sin(2*np.pi*f*2.01*tt)+0.13*np.sin(2*np.pi*f*3.98*tt))*env
        sig[idx:end]+=0.085*bell
    # restrained kick on each beat and soft click on offbeats
    for b in np.arange(0,DURATION,beat):
        idx=int(b*sr); length=min(int(0.17*sr),n-idx)
        tt=np.arange(length,dtype=np.float32)/sr
        kick=np.sin(2*np.pi*(72-35*np.minimum(tt/0.17,1))*tt)*np.exp(-tt*24)
        sig[idx:idx+length]+=0.045*kick
    for b in np.arange(beat/2,DURATION,beat):
        idx=int(b*sr); length=min(int(0.045*sr),n-idx)
        tt=np.arange(length,dtype=np.float32)/sr
        sig[idx:idx+length]+=0.017*np.random.default_rng(int(b*1000)+19).normal(0,1,length)*np.exp(-tt*90)
    # 120 ms equal-power loop seam, and gentle in/out so it can loop without a click.
    seam=int(0.12*sr)
    if seam:
        mix=np.linspace(0,1,seam,dtype=np.float32)
        first=sig[:seam].copy(); last=sig[-seam:].copy()
        cross=last*(1-mix)+first*mix
        sig[:seam]=cross
        sig[-seam:]=cross
    fade=int(0.08*sr)
    sig[:fade]*=np.linspace(0,1,fade,dtype=np.float32)
    sig[-fade:]*=np.linspace(1,0,fade,dtype=np.float32)
    sig=np.clip(sig,-0.35,0.35)
    stereo=np.column_stack([sig,sig]).astype(np.float32)
    pcm=(stereo*32767).astype('<i2')
    with wave.open(str(path),'wb') as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(sr); f.writeframes(pcm.tobytes())


def render(output: Path, voice: Path | None = None):
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.parent/".generated_original_music.wav"
    synth_music(temp)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:","-i",str(temp)]
    if voice:
        cmd += ["-i",str(voice),"-filter_complex","[1:a]volume=0.16,afade=t=in:d=0.15,afade=t=out:st=12.75:d=0.25[m];[2:a]aresample=44100,apad,atrim=0:13,volume=1.0[v];[v][m]sidechaincompress=threshold=0.025:ratio=5:attack=12:release=320:makeup=1[duck];[v][duck]amix=inputs=2:duration=longest:normalize=0[a]","-map","0:v","-map","[a]"]
    else:
        # The synthesized bed measures about -28 LUFS, while YouTube normalises to -14 LUFS,
        # so the music-only draft would otherwise be almost inaudible on a phone.
        cmd += ["-map","0:v","-map","1:a","-af","loudnorm=I=-14:TP=-1.5:LRA=11"]
    cmd += ["-t",str(DURATION),"-c:v","libx264","-preset","veryfast","-crf","22","-pix_fmt","yuv420p","-r",str(FPS),"-c:a","aac","-b:a","128k","-ar","44100","-movflags","+faststart",str(output)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(FRAMES):
            frame=make_frame(i/FPS)
            proc.stdin.write(frame.tobytes())
    except BrokenPipeError:
        proc.stdin.close(); raise RuntimeError("FFmpeg video stream বন্ধ হয়ে গেছে।")
    finally:
        if proc.stdin and not proc.stdin.closed: proc.stdin.close()
    code=proc.wait()
    temp.unlink(missing_ok=True)
    if code:
        raise RuntimeError(f"FFmpeg ব্যর্থ হয়েছে (exit {code}); codec/ফাইল-পাথ পরীক্ষা করুন।")
    print(f"Rendered {output} ({W}x{H}, {FPS} fps, {DURATION:.1f}s; {'voice + ducked music' if voice else 'original music only'})")


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('outputs/short_no_voice.mp4'))
    p.add_argument('--voice',type=Path,default=None,help='Optional user-recorded voice track (WAV/MP3); draft captions stay fixed at 13 s.')
    args=p.parse_args()
    render(args.output.resolve(),args.voice.resolve() if args.voice else None)

if __name__=='__main__':
    main()

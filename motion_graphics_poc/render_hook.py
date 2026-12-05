#!/usr/bin/env python3
"""Render the hook shot: a slow push-in on the AI-generated still, plus Bengali text.

The still (assets/hook_ai_note.jpg) was generated with an AI image model. It is not a
real shop and the note in the hand is not a real 100-taka note, so every render keeps
the "AI দিয়ে তৈরি উদাহরণ" label on screen.

Usage:
  python render_hook.py                    # ../outputs/hook_ai_note.mp4 (with hook text)
  python render_hook.py --clean            # ../outputs/hook_ai_note_clean.mp4 (label only)
  python render_hook.py --duration 3 --output ../outputs/hook_3s.mp4

Output is 1080x1920, 30 fps, H.264, no audio; voice and music are added in editing.
Text is shaped with HarfBuzz and rasterized through FreeType so Bengali stays joined.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_short import CYAN, LIME, WHITE, shaped_mask, smooth  # noqa: E402
from sprites import ease_out, paste_centered, pill_sprite, text_sprite  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE = ROOT.parent / "assets" / "hook_ai_note.jpg"
W, H, FPS = 1080, 1920, 30
ZOOM_END = 1.07            # slow push-in, small enough to keep the dark top area for text
FOCUS = (0.51, 0.66)       # where the note sits in the source image (fractions of width/height)

TAG_TEXT = "ডিজিটাল মার্কেটিং"
BIG_TEXT = "১০০ টাকা"
LINE2_TEXT = "দিলে তুমি কী করবে?"
LABEL_TEXT = "AI দিয়ে তৈরি উদাহরণ"

SAFE_L, SAFE_R = 90, 900   # Shorts UI covers roughly x > 930 on the right
LABEL_X, LABEL_Y = 60, 1352


def source_box(img, zoom):
    """Largest 9:16 region of the source for this zoom, centred on FOCUS, kept inside the image."""
    sw, sh = img.size
    if sw / sh > W / H:
        bh, bw = float(sh), sh * W / H
    else:
        bw, bh = float(sw), sw * H / W
    bw, bh = bw / zoom, bh / zoom
    cx = min(max(FOCUS[0] * sw, bw / 2), sw - bw / 2)
    cy = min(max(FOCUS[1] * sh, bh / 2), sh - bh / 2)
    return (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)


def fit_size(text, size, max_width):
    while size > 24 and shaped_mask(text, size).width > max_width:
        size -= 2
    return size


def top_gradient():
    """Dark-to-clear overlay so the headline stays readable over the shop shelves."""
    strip = Image.new("L", (1, H), 0)
    px = strip.load()
    for y in range(H):
        f = max(0.0, 1 - y / 1000)
        px[0, y] = int(185 * f ** 1.1)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.putalpha(strip.resize((W, H)))
    return layer


class Hook:
    def __init__(self, image_path: Path, with_text: bool):
        self.src = Image.open(image_path).convert("RGB")
        self.with_text = with_text
        self.gradient = top_gradient()
        self.tag = pill_sprite(TAG_TEXT, 46, CYAN, (14, 30, 46, 235), (46, 77, 91))
        big_size = fit_size(BIG_TEXT, 196, SAFE_R - SAFE_L)
        self.big, self.big_pad = text_sprite(BIG_TEXT, big_size, LIME)
        line2_size = fit_size(LINE2_TEXT, 92, SAFE_R - SAFE_L - 70)
        self.line2 = pill_sprite(LINE2_TEXT, line2_size, WHITE, (3, 10, 19, 228), (59, 81, 99))
        self.label = pill_sprite(LABEL_TEXT, 34, WHITE, (0, 0, 0, 185), None, pad_x=24, pad_y=8)

    def frame(self, t, duration):
        zoom = 1 + (ZOOM_END - 1) * ease_out(t / duration)
        img = self.src.resize((W, H), Image.LANCZOS, box=source_box(self.src, zoom))
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=55, threshold=3)).convert("RGBA")
        img.alpha_composite(self.gradient)
        if self.with_text:
            # The subject ("১০০ টাকা") is on screen from the very first frame.
            paste_centered(img, self.big, W / 2, 292 - self.big_pad)
            paste_centered(img, self.tag, W / 2, 196, smooth((t - 0.10) / 0.25))
            a = smooth((t - 0.45) / 0.35)
            paste_centered(img, self.line2, W / 2, 548 + int((1 - a) * 36), a)
        img.alpha_composite(self.label, (LABEL_X, LABEL_Y))
        return img.convert("RGB")


def render(image_path: Path, output: Path, duration: float, with_text: bool):
    output.parent.mkdir(parents=True, exist_ok=True)
    hook = Hook(image_path, with_text)
    frames = round(FPS * duration)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:", "-an", "-c:v", "libx264", "-preset", "medium",
           "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(frames):
            proc.stdin.write(hook.frame(i / FPS, duration).tobytes())
    except BrokenPipeError:
        proc.stdin.close()
        raise RuntimeError("FFmpeg video stream বন্ধ হয়ে গেছে।")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    code = proc.wait()
    if code:
        raise RuntimeError(f"FFmpeg ব্যর্থ হয়েছে (exit {code}); ফাইল-পাথ পরীক্ষা করুন।")
    print(f"Rendered {output} ({W}x{H}, {FPS} fps, {duration:.1f}s; {'hook text + AI label' if with_text else 'AI label only'})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--clean", action="store_true", help="No hook text; the AI label stays.")
    args = p.parse_args()
    output = args.output or (ROOT.parent / "outputs" / ("hook_ai_note_clean.mp4" if args.clean else "hook_ai_note.mp4"))
    render(args.image.resolve(), output.resolve(), args.duration, not args.clean)


if __name__ == "__main__":
    main()

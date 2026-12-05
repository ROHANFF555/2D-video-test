"""Small reusable sprite helpers for the 2D renderers: eased motion, text with a soft glow, pills."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter

from render_short import shaped_mask


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def text_sprite(text, size, color, shadow=True, alpha=1.0):
    """A small RGBA sprite (mask plus soft dark glow) to composite at a position."""
    mask = shaped_mask(text, size)
    pad = max(6, size // 5)
    sprite = Image.new("RGBA", (mask.width + pad * 2, mask.height + pad * 2), (0, 0, 0, 0))
    if shadow:
        glow = mask.filter(ImageFilter.GaussianBlur(max(3, size // 9)))
        tint = Image.new("RGBA", mask.size, (0, 0, 0, int(215 * alpha)))
        sprite.paste(tint, (pad + 2, pad + int(size * 0.05)), glow)
    sprite.paste(Image.new("RGBA", mask.size, color + (int(255 * alpha),)), (pad, pad), mask)
    return sprite, pad


def pill_sprite(text, size, fg, bg, border=None, alpha=1.0, pad_x=None, pad_y=None):
    mask = shaped_mask(text, size)
    pad_x = int(size * 0.75) if pad_x is None else pad_x
    pad_y = int(size * 0.26) if pad_y is None else pad_y
    w, h = mask.width + pad_x * 2, mask.height + pad_y * 2
    sprite = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2,
                        fill=(bg[0], bg[1], bg[2], int(bg[3] * alpha)),
                        outline=(border + (int(255 * alpha),)) if border else None, width=2)
    sprite.paste(Image.new("RGBA", mask.size, fg + (int(255 * alpha),)), (pad_x, pad_y), mask)
    return sprite


def paste_centered(frame, sprite, center_x, y, alpha=1.0):
    if alpha <= 0:
        return
    if alpha < 1:
        sprite = sprite.copy()
        sprite.putalpha(sprite.getchannel("A").point(lambda v: int(v * alpha)))
    frame.alpha_composite(sprite, (int(center_x - sprite.width / 2), int(y)))

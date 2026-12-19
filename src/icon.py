"""Creates assets/icon.png with Pillow if it is missing."""
from __future__ import annotations

from pathlib import Path

from src import config


def ensure_icon(path: Path = config.ICON_PATH) -> Path:
    if path.exists():
        return path
    from PIL import Image, ImageDraw, ImageFont
    size = 256
    img = Image.new("RGBA", (size, size), (11, 31, 58, 255))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((20, 20, size - 20, size - 20), radius=36, outline=(46, 111, 219, 255), width=10)
    for i, y in enumerate((70, 105, 140)):
        d.rectangle((55, y, size - 55 - (i * 25), y + 14), fill=(255, 255, 255, 255))
    d.ellipse((140, 150, 215, 225), fill=(214, 69, 69, 255))
    try:
        font = ImageFont.truetype("arialbd.ttf", 56)
    except OSError:
        font = ImageFont.load_default()
    d.text((177, 187), "?", fill="white", anchor="mm", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path

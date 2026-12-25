"""Draws the app's icon (a document with two redacted lines). Run again only to change it:
    uv run --no-sync python packaging/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
im = Image.new("RGBA", (S, S))
d = ImageDraw.Draw(im)
d.rounded_rectangle((32, 32, S - 32, S - 32), 210, fill="#2563eb")
d.rounded_rectangle((262, 190, 762, 834), 56, fill="#ffffff")
for y, x1, color in ((300, 560, "#b8c4d6"), (420, 680, "#14213d"), (560, 680, "#14213d"), (700, 600, "#b8c4d6")):
    h = 84 if color == "#14213d" else 44
    d.rounded_rectangle((344, y, x1, y + h), 16, fill=color)
data = Path(__file__).parent.parent / "src" / "idredact" / "data"
im.resize((256, 256), Image.LANCZOS).save(data / "icon.png")
mac = Image.new("RGBA", (S, S))                      # icons on a Mac have a margin
mac.paste(im.resize((840, 840), Image.LANCZOS), (92, 92))
mac.save(Path(__file__).parent / "icon.icns")
im.save(data / "icon.ico", sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])

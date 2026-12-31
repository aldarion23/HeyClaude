"""Draws the program icon: the green dot of the tray icon."""
from pathlib import Path

from PIL import Image, ImageDraw

size = 256
image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
ImageDraw.Draw(image).ellipse((24, 24, size - 24, size - 24), fill="#2e9e4f")
image.save(Path(__file__).with_name("heyclaude.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (256, 256)])

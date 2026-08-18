"""Title cards for the reel, rendered at the recording's own resolution.

Lines are set on their font's own line height rather than on the tight bounding box of the
glyphs, so the spacing does not change with whether a line happens to contain a descender.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

W, H = int(sys.argv[1]), int(sys.argv[2])
OUT = sys.argv[3]
ACCENT = (112, 237, 183)
GREY = (145, 145, 145)
WHITE = (255, 255, 255)

FACES = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]

def font(size):
    for path in FACES:
        try:
            return ImageFont.truetype(path, size, index=1 if path.endswith(".ttc") else 0)
        except OSError:
            continue
    return ImageFont.load_default()

def card(lines, name):
    """lines: (text, size, colour, leading-after-as-multiple-of-size)."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    laid = []
    for text, size, colour, lead in lines:
        f = font(size)
        ascent, descent = f.getmetrics()
        laid.append((text, f, colour, ascent + descent, size * lead))
    block = sum(h for _, _, _, h, _ in laid) + sum(g for *_, g in laid[:-1])
    y = (H - block) / 2
    for text, f, colour, height, gap in laid:
        width = draw.textlength(text, font=f)
        draw.text(((W - width) / 2, y), text, font=f, fill=colour)
        y += height + gap
    img.save(f"{OUT}/{name}.png")

card([
    ("Six models.", 126, WHITE, 0.02),
    ("One iPhone.", 126, WHITE, 0.42),
    ("Every number measured on device.", 54, ACCENT, 0.30),
    ("ExecuTorch  ·  Core ML delegate", 40, GREY, 0),
], "card_intro")

card([
    ("The models, with parity cards", 56, WHITE, 0.10),
    ("huggingface.co/mlboydaisuke", 46, ACCENT, 0.85),
    ("The app", 56, WHITE, 0.10),
    ("github.com/john-rocky/etshowreel-ios", 42, ACCENT, 0),
], "card_outro")
print("rendered")

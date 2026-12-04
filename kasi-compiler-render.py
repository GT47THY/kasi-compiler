"""Render the aligned 1920x1080 KASI Compiler poster with Pillow."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 2
W, H = 1920, 1080
WS, HS = W * S, H * S

M = 110
CW = 375
CH = 372
GAP = 66
CY = 368

FONT_DIR = Path(r"C:\Windows\Fonts")
OUTPUT = Path(__file__).with_name("kasi-compiler-1080p.png")

_FONT_CACHE = {}


def hx(value, alpha=255):
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha)


def lerp_color(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def gradient(stops, t):
    t = min(1.0, max(0.0, t))
    for index in range(len(stops) - 1):
        p0, c0 = stops[index]
        p1, c1 = stops[index + 1]
        if t <= p1:
            local = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            return lerp_color(c0, c1, local)
    return stops[-1][1]


def get_font(size, weight=400, mono=False):
    key = (size, weight, mono)
    if key not in _FONT_CACHE:
        if mono:
            name = "consolab.ttf" if weight >= 700 else "consola.ttf"
        elif weight >= 800:
            name = "segoeuib.ttf"
        elif weight >= 700:
            name = "seguisb.ttf"
        else:
            name = "segoeui.ttf"
        _FONT_CACHE[key] = ImageFont.truetype(str(FONT_DIR / name), round(size * S))
    return _FONT_CACHE[key]


# Base gradient with radial glows.
yy, xx = np.indices((HS, WS), dtype=np.float32)
t = (xx / (WS - 1) + yy / (HS - 1)) / 2.0
base = np.zeros((HS, WS, 3), dtype=np.float32)
start = np.array(hx("#050812")[:3], dtype=np.float32)
middle = np.array(hx("#081225")[:3], dtype=np.float32)
for channel in range(3):
    base[..., channel] = np.interp(
        t, [0.0, 0.5, 1.0], [start[channel], middle[channel], start[channel]]
    )


def add_radial(cx, cy, radius, color, alpha):
    distance = np.sqrt((xx - cx * S) ** 2 + (yy - cy * S) ** 2)
    amount = (np.clip(1.0 - distance / (radius * S), 0.0, 1.0) * alpha)[..., None]
    rgb = np.array(color[:3], dtype=np.float32)
    base[:] = base * (1.0 - amount) + rgb * amount


add_radial(1500, 180, 620, hx("#5c4aff"), 0.30)
add_radial(260, 900, 620, hx("#00d6ff"), 0.22)

img = Image.fromarray(base.astype(np.uint8)).convert("RGBA")


def composite(layer):
    global img
    img = Image.alpha_composite(img, layer)


def rounded_box(x0, y0, w, h, radius, fill, outline=None, width=2):
    layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    bbox = (
        round(x0 * S),
        round(y0 * S),
        round((x0 + w) * S),
        round((y0 + h) * S),
    )
    draw.rounded_rectangle(
        bbox, radius=round(radius * S), fill=fill, outline=outline, width=max(1, round(width * S))
    )
    composite(layer)


def rounded_gradient_box(x0, y0, w, h, radius, stops, vertical, outline=None, width=2):
    pw, ph = round(w * S), round(h * S)
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    if vertical:
        for index in range(ph):
            color = gradient(stops, index / max(1, ph - 1))
            pd.line([(0, index), (pw, index)], fill=color)
    else:
        for index in range(pw):
            color = gradient(stops, index / max(1, pw - 1))
            pd.line([(index, 0), (index, ph)], fill=color)

    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, pw - 1, ph - 1), radius=round(radius * S), fill=255
    )
    layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
    layer.paste(patch, (round(x0 * S), round(y0 * S)), mask)
    if outline:
        ImageDraw.Draw(layer).rounded_rectangle(
            (
                round(x0 * S),
                round(y0 * S),
                round((x0 + w) * S),
                round((y0 + h) * S),
            ),
            radius=round(radius * S),
            outline=outline,
            width=max(1, round(width * S)),
        )
    composite(layer)


def gradient_rect(x0, y0, w, h, stops, vertical=False):
    rounded_gradient_box(x0, y0, w, h, 0, stops, vertical)


def line(x0, y0, x1, y1, color, width=2):
    layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(
        [
            (round(x0 * S), round(y0 * S)),
            (round(x1 * S), round(y1 * S)),
        ],
        fill=color,
        width=max(1, round(width * S)),
    )
    composite(layer)


def text(x0, y0, value, size, color, weight=400, mono=False, anchor="ls"):
    draw = ImageDraw.Draw(img)
    draw.text(
        (round(x0 * S), round(y0 * S)),
        value,
        font=get_font(size, weight, mono),
        fill=color,
        anchor=anchor,
    )


def gradient_text(x0, y0, value, size, weight, stops, gx0, gx1):
    font = get_font(size, weight)
    draw = ImageDraw.Draw(img)
    position = (round(x0 * S), round(y0 * S))
    bbox = draw.textbbox(position, value, font=font, anchor="ls")
    pw, ph = bbox[2] - bbox[0], bbox[3] - bbox[1]
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    for index in range(pw):
        color = gradient(stops, (bbox[0] + index - gx0 * S) / ((gx1 - gx0) * S))
        pd.line([(index, 0), (index, ph)], fill=color)
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).text(
        (position[0] - bbox[0], position[1] - bbox[1]),
        value,
        font=font,
        fill=255,
        anchor="ls",
    )
    layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
    layer.paste(patch, (bbox[0], bbox[1]), mask)
    composite(layer)


# Grid and decorative rings.
grid_layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
gd = ImageDraw.Draw(grid_layer)
grid_color = (120, 190, 255, 14)
for index in range(0, W + 1, 64):
    gd.line([(index * S, 0), (index * S, HS)], fill=grid_color, width=S)
for index in range(0, H + 1, 64):
    gd.line([(0, index * S), (WS, index * S)], fill=grid_color, width=S)
composite(grid_layer)

ring_layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
rd = ImageDraw.Draw(ring_layer)
ring_color = (120, 230, 255, 33)
for radius in (500, 650):
    cx, cy = 1680, -140
    rd.ellipse(
        (
            (cx - radius) * S,
            (cy - radius) * S,
            (cx + radius) * S,
            (cy + radius) * S,
        ),
        outline=ring_color,
        width=2 * S,
    )
composite(ring_layer)

# Header.
rounded_box(M, 86, 420, 46, 23, hx("#071426", 209), hx("#63e6ff", 89))
dot_layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
ImageDraw.Draw(dot_layer).ellipse(
    ((M + 21) * S, 103 * S, (M + 33) * S, 115 * S), fill=hx("#5df2d0")
)
composite(dot_layer)
text(M + 48, 117, "AHEAD-OF-TIME PYTHON COMPILER", 19, hx("#79e6ff"), weight=700)

gradient_text(
    M,
    232,
    "KASI COMPILER",
    104,
    800,
    [
        (0.0, (255, 255, 255, 255)),
        (0.5, (132, 240, 255, 255)),
        (1.0, (169, 155, 255, 255)),
    ],
    M,
    M + 900,
)
text(
    M,
    282,
    "Python source  →  inferred types  →  C  →  native executable",
    30,
    hx("#9ab4cc"),
)

# Cards.
accents = [hx("#65e6ff"), hx("#a99bff"), hx("#ff9d6c"), hx("#62f3c2")]
card_x = [M + index * (CW + GAP) for index in range(4)]
for x0, accent in zip(card_x, accents):
    rounded_gradient_box(
        x0,
        CY,
        CW,
        CH,
        26,
        [
            (0.0, hx("#11223d", 247)),
            (1.0, hx("#081223", 247)),
        ],
        vertical=True,
        outline=hx("#8cc8ff", 51),
    )
    gradient_rect(
        x0,
        CY,
        CW,
        4,
        [
            (0.0, (accent[0], accent[1], accent[2], 0)),
            (0.5, accent),
            (1.0, (accent[0], accent[1], accent[2], 0)),
        ],
    )

stages = ["01 · SOURCE", "02 · INFER", "03 · EMIT", "04 · RUN"]
suffixes = [".py", "ast", ".c", "exe"]
for x0, stage, suffix, accent in zip(card_x, stages, suffixes, accents):
    text(x0 + 28, 414, stage, 18, accent, weight=800)
    text(x0 + CW - 28, 414, suffix, 17, hx("#5e7792"), weight=700, mono=True, anchor="rs")
    line(x0 + 28, 430, x0 + CW - 28, 430, hx("#ffffff", 15), 1)

c0, c1, c2, c3 = card_x

# Card 1: source.
for value, y0, color in (
    ("for i in range(40000000):", 488, hx("#cfe3f5")),
    ("    total += i", 524, hx("#cfe3f5")),
    ("print(total)", 560, hx("#7de6ff")),
    ("# no annotations", 596, hx("#5f7892")),
):
    text(c0 + 28, y0, value, 22, color, mono=True)

# Card 2: inference lattice.
def lattice_box(x0, y0, w, label):
    rounded_box(
        x0, y0, w, 48, 12, hx("#362b70", 115), hx("#a99bff", 140)
    )
    text(x0 + w / 2, y0 + 31, label, 19, hx("#dcd5ff"), weight=700, mono=True, anchor="ms")


lattice_box(c1 + 28, 480, 120, "int")
lattice_box(c1 + 180, 544, 160, "int64_t")
lattice_box(c1 + 28, 600, 120, "range")
line(c1 + 148, 504, c1 + 180, 568, hx("#a99bff", 115), 2)
line(c1 + 148, 624, c1 + 180, 568, hx("#a99bff", 115), 2)

# Card 3: emitted C.
for value, y0 in (
    ("int64_t total = 0;", 488),
    ("for (int64_t i = 0;", 524),
    ("    i < 40000000; ++i)", 560),
    ("  total += i;", 596),
):
    text(c2 + 28, y0, value, 22, hx("#cfe3f5"), mono=True)

# Card 4: native binary.
rounded_box(c3 + 80, 456, 215, 160, 26, hx("#0a1d20", 242), hx("#62f3c2", 153))
for index in range(round(c3 + 82), round(c3 + 295), 16):
    line(index, 458, index, 614, hx("#62f3c2", 26), 1)
text(c3 + 187.5, 552, "K", 86, hx("#8affd7"), weight=800, anchor="ms")
text(c3 + 187.5, 648, "STANDALONE BINARY", 19, hx("#7fe9c6"), weight=700, anchor="ms")

# Consistent titles and details.
titles = ["Normal Python", "Type lattice", "Native C", "Native executable"]
details = [
    "No decorators. No rewrites. No annotations.",
    "int → int64_t · range → native loop",
    "Boxing removed; checks elided",
    "No CPython ABI. No Python runtime.",
]
for x0, title, detail in zip(card_x, titles, details):
    text(x0 + 28, 676, title, 34, hx("#f3fbff"), weight=700)
    text(x0 + 28, 708, detail, 20, hx("#8ea9c2"))

# Arrows between cards.
def arrow(end_of_card, start_of_next_card):
    y0 = 546
    shaft_start = end_of_card + 5
    shaft_end = start_of_next_card - 18
    tip = start_of_next_card - 5
    gradient_rect(
        shaft_start,
        y0 - 2,
        shaft_end - shaft_start,
        4,
        [
            (0.0, hx("#75e2ff", 46)),
            (1.0, hx("#9cecff", 250)),
        ],
    )
    layer = Image.new("RGBA", (WS, HS), (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(
        [
            (round(tip * S), round(y0 * S)),
            (round(shaft_end * S), round((y0 - 11) * S)),
            (round(shaft_end * S), round((y0 + 11) * S)),
        ],
        fill=hx("#9cecff"),
    )
    composite(layer)


for index in range(3):
    arrow(card_x[index] + CW, card_x[index + 1])

# Badges aligned to the same content width as the cards.
badges = [
    ("466×", "MEASURED ON 40M LOOP", hx("#ffd08a"), 46),
    ("100×", "LARGE COMPUTE WORKLOADS", hx("#c2b4ff"), 46),
    ("MULTICORE", "SAFE AUTOMATIC REDUCTIONS", hx("#7ef2ca"), 38),
    ("0", "ANNOTATIONS REQUIRED", hx("#ffffff"), 46),
]
BW, BGAP = 408, 22
for index, (value, label, color, size) in enumerate(badges):
    x0 = M + index * (BW + BGAP)
    rounded_box(x0, 856, BW, 108, 20, hx("#091528", 219), hx("#ffffff", 36))
    text(x0 + 28, 920, value, size, color, weight=800)
    text(x0 + 28, 948, label, 14, hx("#7e9bb5"), weight=700)

text(M, 1036, "KASI COMPILER · MIT LICENSE · v0.2.0+", 17, hx("#4f6c87"))
text(W - M, 1036, "parse → infer → emit C → compile native", 17, hx("#4f6c87"), anchor="rs")

final = img.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
final.save(OUTPUT, "PNG")
print(f"saved {OUTPUT} ({final.width}x{final.height})")

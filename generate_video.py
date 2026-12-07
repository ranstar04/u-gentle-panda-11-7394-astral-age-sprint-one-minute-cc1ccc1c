#!/usr/bin/env python3
"""Astral Age Sprint — video generator (runs on the author's machine).

Builds the 60-second vertical pilot for the 80s New Age space-magic
fantasy series, entirely from procedural code: every frame is painted
with Pillow + numpy (nebula noise, chrome geometry, glowing sigils),
the hooded traveller Lyra is drawn the same way in every shot, and the
synth-pad soundtrack is synthesised sample by sample. No borrowed
clips, art, music or characters anywhere.

Pipeline:
  1. paint 8 scene stills (1080x1920) into build/scenes/
  2. slow Ken Burns zoom on each still (ffmpeg zoompan), 0.8s crossfades
  3. synth-pad WAV (numpy) mixed under the picture
  4. video.mp4 (H.264 + AAC, 1080x1920, 60s) + keyframes.jpg via the
     exact ffprobe/ffmpeg commands published in the bounty rules

Usage:  python3 generate_video.py
Requires: Pillow, numpy, ffmpeg/ffprobe on PATH.
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 25
SEG = 8.2          # seconds per scene clip (0.8s xfade overlap -> 60s total)
XFADE = 0.8
DURATION = 60.0
ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(ROOT, "build")
SCENES = os.path.join(BUILD, "scenes")

SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

rng_global = np.random.default_rng(1987)


# ---------------------------------------------------------------- helpers
def vgrad(top, bottom):
    """Vertical RGB gradient as an array."""
    t = np.linspace(0, 1, H)[:, None, None]
    top = np.array(top, dtype=float)
    bottom = np.array(bottom, dtype=float)
    arr = top + (bottom - top) * t
    return np.repeat(np.repeat(arr, W, axis=1), 1, axis=2).astype(np.uint8)


def noise_field(seed, coarse=24, blur=90):
    """Smooth cloudy value-noise field, values 0..1."""
    rng = np.random.default_rng(seed)
    small = rng.random((H // coarse + 2, W // coarse + 2)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(
        (W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(img, dtype=float) / 255.0
    return (a - a.min()) / max(a.max() - a.min(), 1e-6)


def screen(base, layer):
    """Screen-blend a float layer (0..1, HxWx3) over a uint8 image."""
    b = base.astype(float) / 255.0
    out = 1.0 - (1.0 - b) * (1.0 - np.clip(layer, 0, 1))
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def add_glow(img, draw_fn, blur=18, strength=1.0):
    """Draw shapes on a layer, blur it, screen it back (glow)."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(layer, dtype=float) / 255.0 * strength
    return Image.fromarray(screen(np.asarray(img), arr))


def stars(img, n, seed, ymax=None, bright=1.0):
    rng = np.random.default_rng(seed)
    d = ImageDraw.Draw(img, "RGBA")
    ymax = ymax or H
    for _ in range(n):
        x = float(rng.uniform(0, W))
        y = float(rng.uniform(0, ymax))
        r = float(rng.uniform(0.6, 2.4))
        a = int(rng.uniform(90, 255) * bright)
        tint = tuple(int(v) for v in rng.choice(
            [(255, 255, 255), (200, 220, 255), (255, 230, 200)]))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (a,))
        if r > 1.9:
            d.line([x - r * 4, y, x + r * 4, y], fill=tint + (a // 3,), width=1)
            d.line([x, y - r * 4, x, y + r * 4], fill=tint + (a // 3,), width=1)
    return img


def nebula(img, seed, colours, strength=0.55):
    """Wash tinted cloudy nebula bands across the frame.

    Alpha-composited (not screen-blended): the dark sky stays dark and
    the clouds read as coloured wisps instead of a grey wash.
    """
    base = np.asarray(img).astype(float)
    acc = np.zeros((H, W, 3))
    wsum = np.zeros((H, W))
    for i, col in enumerate(colours):
        f = noise_field(seed + i * 7, coarse=18 + i * 6, blur=70 + i * 20)
        f = np.clip((f - 0.52) * 2.6, 0, 1) ** 1.4
        acc += f[..., None] * np.array(col, dtype=float)[None, None, :]
        wsum += f
    a = np.clip(wsum * strength, 0, 0.85)[..., None]
    avg = np.zeros_like(acc)
    nz = wsum > 0
    avg[nz] = acc[nz] / wsum[nz][:, None]
    out = base * (1.0 - a) + avg * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def chrome_poly(img, pts, base=(150, 170, 200), hi=(235, 245, 255)):
    """A polygon filled with a diagonal chrome gradient + bright edge."""
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    grad = np.zeros((H, W, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    t = np.clip((xx / W * 0.7 + yy / H * 0.3), 0, 1)
    for c in range(3):
        grad[..., c] = (np.array(base)[c] + (np.array(hi)[c] - np.array(base)[c]) * t)
    grad_img = Image.fromarray(grad)
    out = img.copy()
    out.paste(grad_img, (0, 0), mask)
    d = ImageDraw.Draw(out)
    d.line(pts + [pts[0]], fill=(240, 248, 255), width=3)
    return out


def draw_sigil(d, cx, cy, r, colour, width=4):
    """Glowing rune circle: rings, spokes, glyph ticks, inner star."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=width)
    d.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78],
              outline=colour, width=max(2, width - 2))
    for k in range(12):
        a = math.pi * 2 * k / 12
        x1 = cx + math.cos(a) * r * 0.78
        y1 = cy + math.sin(a) * r * 0.78
        x2 = cx + math.cos(a) * r
        y2 = cy + math.sin(a) * r
        d.line([x1, y1, x2, y2], fill=colour, width=max(2, width - 1))
        gx = cx + math.cos(a) * r * 0.62
        gy = cy + math.sin(a) * r * 0.62
        d.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], outline=colour, width=2)
    for k in range(5):
        a = -math.pi / 2 + k * 2 * math.pi / 5
        b = -math.pi / 2 + (k + 2) * 2 * math.pi / 5
        d.line([cx + math.cos(a) * r * 0.45, cy + math.sin(a) * r * 0.45,
                cx + math.cos(b) * r * 0.45, cy + math.sin(b) * r * 0.45],
               fill=colour, width=3)
    d.ellipse([cx - r * 0.16, cy - r * 0.16, cx + r * 0.16, cy + r * 0.16],
              outline=colour, width=3)


def spaced_text(img, cx, y, text, font, fill, spacing=14):
    """Centre text with manual letter spacing (80s title-card feel)."""
    d = ImageDraw.Draw(img, "RGBA")
    widths = [d.textlength(ch, font=font) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = cx - total / 2
    for ch, wch in zip(text, widths):
        d.text((x, y), ch, font=font, fill=fill)
        x += wch + spacing
    return total


def traveller(img, x, y, s, pose="stand", cloak=(38, 22, 74),
              rim=(140, 220, 255), trim=(255, 205, 110)):
    """Lyra, the hooded traveller — same silhouette in every shot.

    x, y: feet position. s: full height in px. pose: stand/walk/reach/raise.
    """
    d = ImageDraw.Draw(img, "RGBA")
    # glow behind the staff orb first
    orb_x = x + 0.26 * s
    orb_y = y - 0.98 * s if pose == "raise" else y - 0.88 * s
    img2 = add_glow(img, lambda g: g.ellipse(
        [orb_x - 26, orb_y - 26, orb_x + 26, orb_y + 26],
        fill=(255, 215, 130)), blur=22, strength=0.9)
    d = ImageDraw.Draw(img2, "RGBA")
    # cloak: shoulders -> flared hem
    hem = 0.30 * s if pose != "walk" else 0.34 * s
    cloak_pts = [(x - 0.15 * s, y - 0.66 * s), (x + 0.15 * s, y - 0.66 * s),
                 (x + hem, y + 0.02 * s), (x + hem * 0.82, y + 0.02 * s),
                 (x + 0.10 * s, y), (x - 0.10 * s, y),
                 (x - hem * 0.82, y + 0.02 * s), (x - hem, y + 0.02 * s)]
    d.polygon(cloak_pts, fill=cloak + (255,))
    # hood + shadowed face
    d.ellipse([x - 0.13 * s, y - 0.86 * s, x + 0.13 * s, y - 0.60 * s],
              fill=cloak + (255,))
    d.ellipse([x - 0.075 * s, y - 0.80 * s, x + 0.075 * s, y - 0.64 * s],
              fill=(6, 4, 16, 255))
    # two ember eyes — the one constant that identifies her
    d.ellipse([x - 0.045 * s, y - 0.735 * s, x - 0.018 * s, y - 0.71 * s],
              fill=(255, 205, 110, 255))
    d.ellipse([x + 0.018 * s, y - 0.735 * s, x + 0.045 * s, y - 0.71 * s],
              fill=(255, 205, 110, 255))
    # gold hem trim + rim light on the starboard edge
    d.line([(x - hem * 0.82, y + 0.005 * s), (x + hem * 0.82, y + 0.005 * s)],
           fill=trim + (255,), width=max(2, int(s * 0.012)))
    d.line([(x + 0.15 * s, y - 0.66 * s), (x + hem, y + 0.02 * s)],
           fill=rim + (220,), width=max(2, int(s * 0.014)))
    # staff
    top_x = orb_x
    top_y = orb_y
    d.line([(x + 0.24 * s, y + 0.01 * s), (top_x, top_y)],
           fill=(90, 70, 130, 255), width=max(3, int(s * 0.016)))
    d.ellipse([orb_x - 0.045 * s, orb_y - 0.045 * s,
               orb_x + 0.045 * s, orb_y + 0.045 * s],
              fill=(255, 225, 150, 255))
    d.ellipse([orb_x - 0.02 * s, orb_y - 0.02 * s,
               orb_x + 0.02 * s, orb_y + 0.02 * s],
              fill=(255, 255, 230, 255))
    if pose == "reach":
        d.line([(x + 0.12 * s, y - 0.55 * s), (x + 0.42 * s, y - 0.72 * s)],
               fill=cloak + (255,), width=max(3, int(s * 0.03)))
    return img2


# ---------------------------------------------------------------- scenes
def ridge(img, y_base, colour=(16, 10, 34)):
    """Chrome ridge silhouette along the bottom of the frame."""
    d = ImageDraw.Draw(img, "RGBA")
    pts = [(0, H), (0, y_base + 60)]
    rng = np.random.default_rng(11)
    for x in range(0, W + 1, 90):
        pts.append((x, y_base + float(rng.uniform(-70, 40))))
    pts += [(W, y_base + 40), (W, H)]
    d.polygon(pts, fill=colour + (255,))
    d.line(pts[1:-1], fill=(120, 180, 255, 160), width=2)
    return img


def scene_01():
    """Opening: Lyra on the ridge under a huge nebula — title card."""
    img = Image.fromarray(vgrad((8, 4, 30), (52, 18, 78)))
    img = nebula(img, 101, [(150, 60, 160), (40, 120, 170), (200, 90, 90)], 0.6)
    img = stars(img, 420, 5)
    # ringed planet low on the horizon
    img = add_glow(img, lambda g: g.ellipse([690, 700, 1010, 1020],
                                            fill=(190, 120, 200)), blur=30)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([700, 710, 1000, 1010], fill=(214, 164, 214, 255))
    d.ellipse([700, 710, 1000, 1010], outline=(240, 200, 240, 255), width=3)
    d.ellipse([640, 830, 1060, 900], outline=(200, 160, 220, 200), width=5)
    img = ridge(img, 1560)
    img = traveller(img, 540, 1560, 430, pose="stand")
    img = add_glow(img, lambda g: g.ellipse([500, 1080, 580, 1160],
                                            fill=(255, 210, 120)), blur=26)
    title = ImageFont.truetype(SERIF, 92)
    small = ImageFont.truetype(SANS, 34)
    spaced_text(img, W // 2, 300, "ASTRAL AGE", title, (245, 235, 255, 255), 16)
    spaced_text(img, W // 2, 450, "ONE MINUTE OF STAR MAGIC", small,
                (200, 220, 255, 230), 10)
    d = ImageDraw.Draw(img, "RGBA")
    d.line([330, 540, 750, 540], fill=(255, 205, 110, 220), width=3)
    return img


def scene_02():
    """Nebula close: chrome rings turn through magenta/teal cloud."""
    img = Image.fromarray(vgrad((30, 6, 48), (10, 30, 60)))
    img = nebula(img, 202, [(210, 70, 150), (30, 160, 170), (120, 60, 190)], 0.75)
    img = stars(img, 300, 9)
    d = ImageDraw.Draw(img, "RGBA")
    for k, (cx, cy, rx, ry, wdt) in enumerate(
            [(540, 900, 430, 130, 6), (540, 900, 330, 100, 4),
             (540, 900, 520, 160, 3)]):
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                  outline=(200, 230, 255, 220), width=wdt)
    img = add_glow(img, lambda g: draw_sigil(g, 540, 900, 150,
                                             (140, 240, 255)), blur=16)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, 540, 900, 150, (190, 240, 255), 4)
    # floating shard with Lyra, small and far away
    img = chrome_poly(img, [(180, 1620), (420, 1560), (380, 1700), (200, 1740)],
                      base=(90, 100, 140), hi=(220, 230, 255))
    img = traveller(img, 300, 1600, 190, pose="stand")
    return img


def scene_03():
    """Chrome geometry city: pyramids, spires, a bridge of light."""
    img = Image.fromarray(vgrad((6, 8, 34), (40, 14, 66)))
    img = nebula(img, 303, [(90, 60, 160), (30, 110, 150)], 0.45)
    img = stars(img, 350, 13)
    # twin moons
    img = add_glow(img, lambda g: (g.ellipse([150, 220, 290, 360],
                                             fill=(200, 220, 255)),
                                   g.ellipse([830, 150, 930, 250],
                                             fill=(255, 210, 170))), blur=24)
    # chrome pyramids and spires
    img = chrome_poly(img, [(80, 1500), (330, 900), (580, 1500)],
                      base=(120, 135, 175), hi=(235, 242, 255))
    img = chrome_poly(img, [(520, 1500), (760, 1050), (1000, 1500)],
                      base=(100, 115, 160), hi=(225, 235, 255))
    img = chrome_poly(img, [(380, 1500), (470, 1180), (560, 1500)],
                      base=(140, 155, 195), hi=(240, 246, 255))
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(700, 1500), (760, 700), (820, 1500)], fill=(150, 165, 205, 255))
    d.line([(760, 700), (760, 1500)], fill=(240, 248, 255, 255), width=3)
    # bridge of light, Lyra walking it
    d.line([(120, 1560), (960, 1380)], fill=(150, 220, 255, 200), width=5)
    d.line([(120, 1572), (960, 1392)], fill=(255, 210, 130, 160), width=2)
    img = traveller(img, 560, 1470, 210, pose="walk")
    img = ridge(img, 1680)
    return img


def scene_04():
    """The sigil gate: a giant rune circle, Lyra before it, staff lit."""
    img = Image.fromarray(vgrad((10, 6, 36), (58, 20, 80)))
    img = nebula(img, 404, [(160, 70, 170), (40, 130, 170)], 0.5)
    img = stars(img, 380, 17)
    img = add_glow(img, lambda g: draw_sigil(g, 540, 880, 380,
                                             (120, 220, 255)), blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, 540, 880, 380, (180, 235, 255), 6)
    draw_sigil(d, 540, 880, 210, (255, 210, 130), 4)
    # light rays from the gate
    for k in range(9):
        a = math.pi * (0.15 + 0.7 * k / 8)
        d.line([540, 880, 540 + math.cos(a) * 900, 880 - math.sin(a) * 900],
               fill=(140, 200, 255, 60), width=6)
    img = ridge(img, 1620)
    img = traveller(img, 540, 1620, 400, pose="stand")
    return img


def scene_05():
    """Through the gate: a star tunnel, Lyra reaching for the light."""
    img = Image.fromarray(vgrad((4, 4, 26), (40, 12, 70)))
    img = nebula(img, 505, [(120, 60, 180), (30, 120, 160)], 0.4)
    d = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(21)
    for _ in range(130):
        a = float(rng.uniform(0, 2 * math.pi))
        r0 = float(rng.uniform(60, 300))
        r1 = r0 + float(rng.uniform(120, 480))
        x0, y0 = 540 + math.cos(a) * r0, 860 + math.sin(a) * r0
        x1, y1 = 540 + math.cos(a) * r1, 860 + math.sin(a) * r1
        col = rng.choice([(180, 220, 255), (255, 200, 140), (220, 160, 255)])
        d.line([x0, y0, x1, y1], fill=tuple(col) + (150,), width=3)
    img = add_glow(img, lambda g: g.ellipse([440, 760, 640, 960],
                                            fill=(255, 240, 200)), blur=40)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([470, 790, 610, 930], fill=(255, 246, 220, 255))
    img = traveller(img, 540, 1500, 380, pose="reach")
    img = ridge(img, 1700)
    return img


def scene_06():
    """Crystal garden: chrome spires and glowing crystals, twin moons."""
    img = Image.fromarray(vgrad((12, 10, 44), (30, 40, 70)))
    img = nebula(img, 606, [(60, 140, 160), (150, 80, 170)], 0.5)
    img = stars(img, 320, 25)
    img = add_glow(img, lambda g: (g.ellipse([180, 240, 300, 360],
                                             fill=(200, 220, 255)),
                                   g.ellipse([820, 200, 910, 290],
                                             fill=(255, 215, 180))), blur=22)
    # faceted crystals
    for pts, base in [([(120, 1600), (240, 1150), (360, 1600)], (90, 160, 180)),
                      ([(700, 1600), (830, 1050), (960, 1600)], (140, 100, 190)),
                      ([(420, 1600), (520, 1300), (620, 1600)], (70, 130, 150))]:
        img = chrome_poly(img, pts, base=base, hi=(230, 240, 255))
    img = add_glow(img, lambda g: draw_sigil(g, 830, 700, 90,
                                             (150, 230, 255)), blur=14)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, 830, 700, 90, (200, 240, 255), 3)
    draw_sigil(d, 240, 560, 60, (255, 210, 130), 3)
    img = ridge(img, 1640)
    img = traveller(img, 500, 1640, 360, pose="stand")
    return img


def scene_07():
    """The remembering: staff raised, the sigil crown blooms above her."""
    img = Image.fromarray(vgrad((16, 6, 40), (70, 22, 84)))
    img = nebula(img, 707, [(200, 80, 150), (60, 130, 180), (220, 120, 90)], 0.65)
    img = stars(img, 400, 29)
    # nebula heart blooming behind her
    img = add_glow(img, lambda g: g.ellipse([340, 500, 740, 900],
                                            fill=(230, 110, 160)), blur=60)
    img = add_glow(img, lambda g: draw_sigil(g, 540, 640, 300,
                                             (255, 190, 120)), blur=22)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, 540, 640, 300, (255, 220, 150), 5)
    d.ellipse([330, 430, 750, 850], outline=(255, 200, 140, 180), width=3)
    img = ridge(img, 1620)
    img = traveller(img, 540, 1620, 430, pose="raise")
    return img


def scene_08():
    """Finale: the same ridge as the opening, now at dawn — she remembers."""
    img = Image.fromarray(vgrad((24, 10, 44), (96, 44, 66)))
    img = nebula(img, 808, [(230, 140, 90), (150, 80, 170), (60, 140, 180)], 0.55)
    img = stars(img, 300, 33)
    img = add_glow(img, lambda g: draw_sigil(g, 540, 760, 170,
                                             (255, 210, 130)), blur=20)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, 540, 760, 170, (255, 225, 160), 4)
    d.ellipse([700, 710, 1000, 1010], fill=(226, 178, 160, 255))
    d.ellipse([640, 830, 1060, 900], outline=(230, 180, 160, 200), width=5)
    img = ridge(img, 1560)
    img = traveller(img, 540, 1560, 430, pose="stand")
    img = add_glow(img, lambda g: g.ellipse([500, 1080, 580, 1160],
                                            fill=(255, 215, 130)), blur=26)
    title = ImageFont.truetype(SERIF, 88)
    small = ImageFont.truetype(SANS, 32)
    spaced_text(img, W // 2, 300, "ASTRAL AGE", title, (245, 235, 255, 255), 16)
    spaced_text(img, W // 2, 440, "THE PILOT CONTINUES", small,
                (255, 215, 150, 230), 10)
    return img


SCENES_FN = [scene_01, scene_02, scene_03, scene_04,
             scene_05, scene_06, scene_07, scene_08]


# ---------------------------------------------------------------- audio
def synth_audio(path):
    """Original synth pads: Am–F–C–G drones + pentatonic bell arpeggio."""
    sr = 44100
    n = int(DURATION * sr)
    t = np.arange(n) / sr
    chords = [(220.00, 261.63, 329.63),   # Am
              (174.61, 220.00, 261.63),   # F
              (130.81, 196.00, 261.63),   # C
              (196.00, 246.94, 293.66)]   # G
    pad = np.zeros(n)
    for ci, chord in enumerate(chords):
        s0, s1 = int(ci * 15 * sr), int((ci + 1) * 15 * sr)
        tt = t[s0:s1]
        env = np.minimum(1.0, np.arange(s1 - s0) / (2.0 * sr))
        env *= np.minimum(1.0, (s1 - s0 - np.arange(s1 - s0)) / (2.0 * sr))
        trem = 0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * tt)
        for f in chord:
            pad[s0:s1] += (np.sin(2 * np.pi * f * tt)
                           + 0.5 * np.sin(2 * np.pi * f * 2.003 * tt)
                           + 0.35 * np.sin(2 * np.pi * f * 0.5 * tt + 0.4)) * env * trem
    pad *= 0.16
    # bell arpeggio, A minor pentatonic
    bells = np.zeros(n)
    pent = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    rng = np.random.default_rng(77)
    note_times = np.arange(1.0, DURATION - 1.0, 1.5)
    for nt in note_times:
        f = float(rng.choice(pent))
        s0 = int(nt * sr)
        ln = min(int(2.4 * sr), n - s0)
        tt = np.arange(ln) / sr
        decay = np.exp(-tt * 2.2)
        bells[s0:s0 + ln] += (np.sin(2 * np.pi * f * tt)
                              + 0.4 * np.sin(2 * np.pi * f * 2.76 * tt)) * decay * 0.22
    # slow shimmer: filtered noise swell
    noise = rng.normal(0, 1, n)
    kernel = np.ones(4096) / 4096
    shimmer = np.convolve(noise, kernel, mode="same") * 0.05
    shimmer *= 0.5 + 0.5 * np.sin(2 * np.pi * t / 30.0)
    mix = pad + bells + shimmer
    fade = np.minimum(1.0, t / 2.0) * np.minimum(1.0, (DURATION - t) / 3.0)
    mix *= fade
    mix /= max(np.abs(mix).max(), 1e-6)
    mix *= 0.72
    stereo = np.stack([mix, mix * 0.97], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- assembly
def run(cmd, **kw):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def build():
    os.makedirs(SCENES, exist_ok=True)
    scene_files = []
    for i, fn in enumerate(SCENES_FN):
        path = os.path.join(SCENES, f"scene-{i}.png")
        print(f"painting scene {i + 1}/8 ...")
        fn().save(path)
        scene_files.append(path)
    audio = os.path.join(BUILD, "audio.wav")
    print("synthesising audio ...")
    synth_audio(audio)

    # Ken Burns clip per scene, then 0.8s crossfades -> exactly 60s
    clips = []
    frames = int(SEG * FPS)
    for i, path in enumerate(scene_files):
        clip = os.path.join(BUILD, f"clip-{i}.mp4")
        run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", path,
             "-vf", f"zoompan=z='min(zoom+0.00045,1.14)':d={frames}:"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS}",
             "-t", str(SEG), "-c:v", "libx264", "-pix_fmt", "yuv420p", clip])
        clips.append(clip)
    # xfade chain
    inputs, filters = [], []
    for c in clips:
        inputs += ["-i", c]
    cur = "[0:v]"
    total = SEG
    for i in range(1, len(clips)):
        off = total - XFADE
        filters.append(f"{cur}[{i}:v]xfade=transition=fade:duration={XFADE}:offset={off:.3f}[v{i}]")
        cur = f"[v{i}]"
        total += SEG - XFADE
    video = os.path.join(ROOT, "video.mp4")
    run(["ffmpeg", "-v", "error", "-y", *inputs, "-i", audio,
         "-filter_complex", ";".join(filters),
         "-map", cur, "-map", f"{len(clips)}:a",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "128k", "-t", str(DURATION),
         "-movflags", "+faststart", video])
    print("video:", video, os.path.getsize(video), "bytes")

    # keyframes.jpg — exactly the commands from the bounty rules
    d = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", video], text=True).strip()
    for i in range(8):
        tt = (i + 0.5) * float(d) / 8
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{tt:.3f}", "-i", video,
             "-frames:v", "1",
             "-vf", "scale=248:441:force_original_aspect_ratio=decrease,"
                    "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(BUILD, f"still-{i}.png")])
    kf = os.path.join(ROOT, "keyframes.jpg")
    run(["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(BUILD, "still-%d.png"),
         "-vf", "tile=4x2:padding=4:color=black",
         "-frames:v", "1", "-q:v", "3", kf])
    print("keyframes:", kf, os.path.getsize(kf), "bytes")
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,codec_name",
         "-show_entries", "format=duration", "-of", "default=nw=1", video],
        text=True)
    print(probe)


if __name__ == "__main__":
    build()

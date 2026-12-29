"""Estimate how a line of text looks from its pixels, whichever engine read it.

The same text is drawn with Vazirmatn (the font `render` writes with) and compared with the photo. That makes size,
weight and slant independent of which letters the line happens to contain.
"""
import functools
import math
import os
import threading

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from .geometry import pad, rectify, size
from .text import script

NAMES = ("font_category", "font_name", "font_size_px", "bold", "italic", "slant_deg", "underline", "text_color",
         "background_color")
CATEGORIES = ("serif", "sans", "handwriting")
FONT = os.path.join(os.path.dirname(__file__), "..", "fonts", "Vazirmatn.ttf")
HEIGHT = 72  # working height of the text
REF = 72  # size of the reference drawing
BOLD = 590  # weights from here on count as bold


def value(v, confidence):
    return {"status": "ok", "value": v, "confidence": round(float(min(1.0, max(0.0, confidence))), 2)}


def unknown():
    return {"status": "unknown", "value": None, "confidence": 0.0}


def unknown_style():
    return {k: unknown() for k in NAMES}


_fonts = threading.local()  # FreeType faces are not safe to share between threads


def reference_font(weight):
    cache = _fonts.__dict__.setdefault("cache", {})
    if weight not in cache:
        cache[weight] = ImageFont.truetype(FONT, REF)
        cache[weight].set_variation_by_axes([weight])
    return cache[weight]


@functools.lru_cache(maxsize=256)
def reference(text, weight):
    """Tight binary drawing of the text."""
    f = reference_font(weight)
    kw = {"font": f, "direction": "rtl" if script(text) == "Arab" else "ltr"}
    im = Image.new("L", (int(f.getlength(text, direction=kw["direction"])) + 2 * REF, 3 * REF), 0)
    ImageDraw.Draw(im).text((REF, 2 * REF - REF // 3), text, fill=255, anchor="ls", **kw)
    a = (np.asarray(im) > 127).astype(np.uint8)
    ys, xs = np.nonzero(a)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else None


def stroke(mask):
    """Typical stroke width."""
    d = cv2.distanceTransform(np.pad(mask, 2), cv2.DIST_L2, 5)
    top = (d >= cv2.dilate(d, np.ones((3, 3)))) & (d > 0.9)
    return 2 * float(np.median(d[top])) - 1 if top.any() else 0.0


def lean(mask):
    """Angle that makes the upright strokes sharpest; positive when the top leans right. And how clear it is."""
    ys, xs = np.nonzero(mask)
    if len(xs) > 12000:
        k = len(xs) // 12000 + 1
        ys, xs = ys[::k], xs[::k]
    off = mask.shape[0]

    def score(a):
        x = xs + (ys - mask.shape[0]) * math.tan(math.radians(a)) + off
        h = np.bincount(x.clip(0).astype(int)).astype(float)
        return (np.diff(np.convolve(h, [0.25, 0.5, 0.25])) ** 2).sum()
    a = max(np.arange(-30, 31, 3.0), key=score)
    a = max(np.arange(a - 2, a + 2.1, 0.5), key=score)
    return float(a), score(a) / max(1e-6, score(0.0))


def distance(crop, back):
    return np.abs(crop.astype(np.int16) - np.int16(back)).max(2).astype(np.uint8)


def find_underline(img, quad, back, cut, k):
    """(found, first row of the line below the top of the text) at the working scale."""
    w, h = size(quad)
    side, below = 1.2 * h, 0.45 * h
    u = (quad[3] - quad[0]) / max(1e-6, float(np.linalg.norm(quad[3] - quad[0])))
    q = pad(quad, side, 0)
    q[2:] += u * below
    crop, _ = rectify(img, q, round((h + below) * k))
    ink = distance(crop, back) > cut
    s, top = round(side * k), round(0.55 * h * k)
    inside = ink[:, s:ink.shape[1] - s]
    if inside.shape[1] < 8:
        return False, None
    # A line may be a little uneven: accept ink in the row above or below.
    near = cv2.dilate(inside.astype(np.uint8), np.ones((3, 1)))
    cover = near.mean(1)
    need = 0.93 if h * 3 > w else 0.85
    rows = [y for y in range(top, len(cover)) if cover[y] >= need]
    if not rows:
        return False, None
    y0 = y1 = rows[0]
    while y1 + 1 < len(cover) and cover[y1 + 1] >= need:
        y1 += 1
    if y1 - y0 > 0.22 * h * k or inside[max(0, y0 - round(0.05 * h * k)) - 1].mean() > 0.6:
        return False, None
    # Ruled paper, table borders and separators go on past the text.
    m = s // 4
    full = cv2.dilate(ink.astype(np.uint8), np.ones((5, 1)))[y0:y1 + 1].max(0)
    if full[:s - m].mean() > 0.7 or full[len(full) - s + m:].mean() > 0.7:
        return False, None
    return True, y0


def colour(px):
    b, g, r = (int(round(float(v))) for v in np.median(px, axis=0))
    return f"#{r:02X}{g:02X}{b:02X}"


class Style:
    def __init__(self, models, threads=1):
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads, o.enable_cpu_mem_arena = threads, 1, False
        self.net = ort.InferenceSession(os.path.join(models, "style.onnx"), o, providers=["CPUExecutionProvider"])

    def category(self, img, quad):
        crop, _ = rectify(img, pad(quad, 0.12 * size(quad)[1]), 40)
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if g.shape[1] > 640:
            x = (g.shape[1] - 640) // 2
            g = g[:, x:x + 640]
        if g.shape[1] < 24:
            return None, 0.0
        g = g.astype(np.float32)
        y = self.net.run(None, {"x": ((g - g.mean()) / (g.std() + 8))[None, None]})[0][0, :, :3].mean(0)
        p = np.exp(y - y.max())
        p /= p.sum()
        return CATEGORIES[int(p.argmax())], float(p.max())

    def __call__(self, img, quad, text):
        out = unknown_style()
        h = size(quad)[1]
        if h < 5:
            return out
        crop, m = rectify(img, pad(quad, 0.15 * h), round(HEIGHT * 1.3))
        k = HEIGHT / h
        # Sharpening filters overshoot at edges, which would falsify the colours.
        plain = crop if k < 0.7 else cv2.warpPerspective(img, m, crop.shape[1::-1], flags=cv2.INTER_LINEAR,
                                                         borderMode=cv2.BORDER_REPLICATE)
        # Background first, then ink as whatever is clearly different from it.
        back = np.median(crop.reshape(-1, 3), axis=0)
        d = distance(crop, back)
        cut, mask = cv2.threshold(cv2.GaussianBlur(d, (3, 3), 0), 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if cut < 12 or not 0.01 < mask.mean() < 0.6:
            return out
        far = cv2.dilate(mask, np.ones((5, 5))) == 0
        if far.sum() > 50:
            px = plain[far]
            back = np.median(px, axis=0)
            spread = float(np.abs(px - back).max(1).mean())
            out["background_color"] = value(colour(px), 1 - spread / 60)
        deep = cv2.distanceTransform(mask, cv2.DIST_L2, 5)  # middle of the strokes
        if 2 * np.percentile(deep[mask > 0], 92) / k > 2.5:
            core = plain[deep >= np.percentile(deep[mask > 0], 92)]
        else:  # strokes about a pixel wide are blended with the background everywhere; take the strongest pixels
            core = crop[(mask > 0) & (d >= np.percentile(d[mask > 0], 70))]
        spread = float(np.abs(core - np.median(core, axis=0)).max(1).mean())
        # Thin strokes never reach their full colour in a small image.
        out["text_color"] = value(colour(core), (1 - spread / 80) * min(1.0, 0.5 + h / 40))

        found, row = find_underline(img, quad, back, cut, k)
        out["underline"] = value(found, 0.85 if h >= 12 else 0.6)
        m = round(0.15 * HEIGHT)
        if found and row < HEIGHT + 2:
            mask[m + row - 1:] = 0
        else:
            mask[m + HEIGHT + 2:] = 0  # the margin may touch the next line
        mask[:max(0, m - 2)] = 0
        rows = np.flatnonzero(mask.any(1))
        ref = reference(text, 400)
        if ref is None or len(rows) < 8:
            return out
        tall = rows[-1] - rows[0] + 1 if found else HEIGHT
        kind = script(text)
        letters = sum(c.isalnum() for c in text)
        cat, sure = self.category(img, quad) if kind == "Latn" and letters >= 2 else (None, 0.0)
        if cat and sure >= 0.6:
            out["font_category"] = value(cat, sure)
        hand = cat == "handwriting" and sure >= 0.6
        font_size = tall / k * REF / ref.shape[0]
        out["font_size_px"] = value(round(font_size, 1), 0.5 if hand or kind != "Latn" else 0.85 if letters > 2 else 0.6)

        ys, xs = np.nonzero(mask)
        mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        a, clear = lean(mask)
        a0, _ = lean(ref)
        a = a - a0 if abs(a - a0) >= 1.5 else 0.0
        certain = min(0.95, 0.4 + 0.08 * min(letters, 5) + 0.3 * min(1.0, abs(clear - 1)))
        if kind != "Latn" or letters < 3:
            certain *= 0.6
        out["slant_deg"] = value(round(a, 1), certain)
        if not hand and letters >= 3:
            out["italic"] = value(bool(5 <= a <= 28), certain * min(1.0, 0.6 + abs(a - 5) / 12))
        if not hand and h >= 8:
            # Stroke width per font size, between the regular and the bold drawing.
            s = stroke(mask) * ref.shape[0] / tall
            light, heavy = stroke(ref), stroke(reference(text, 700))
            if heavy > light:
                weight = 400 + 300 * (s - light) / (heavy - light)
                # Tiny text looks heavier than it is, and serif fonts have thinner strokes.
                limit = BOLD + (70 if h < 18 else 0) - (50 if cat == "serif" and h >= 18 else 0)
                out["bold"] = value(bool(weight >= limit), (0.5 + abs(weight - limit) / 350) * min(1.0, 0.5 + h / 40))
        return out

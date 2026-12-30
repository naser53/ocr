"""Replace text in a photo: erase the old ink, then write the new text at the same place, angle and size."""
import functools
import math
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import angle, angle_diff, pad, rectify, size
from .style import FONT, HEIGHT, colour, distance

MIN_SIZE = 8.0
CAP = 0.72  # height of capitals and ascenders of the font, per font size


def base_direction(text):
    for c in text:
        b = unicodedata.bidirectional(c)
        if b in ("R", "AL"):
            return "rtl"
        if b == "L":
            return "ltr"
    return "rtl" if any(unicodedata.bidirectional(c) == "AN" or "۰" <= c <= "۹" for c in text) else "ltr"


def font(px, weight):
    f = ImageFont.truetype(FONT, px)
    f.set_variation_by_axes([weight])
    return f


@functools.lru_cache(maxsize=4096)
def has_glyph(c):
    if c.isspace() or unicodedata.category(c) in ("Cf", "Mn", "Me"):
        return True
    f = ImageFont.truetype(FONT, 32)
    a, b = f.getmask(c), f.getmask("\U0010fffe")
    return a.size != b.size or bytes(a) != bytes(b)


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))


def without_rules(ink):
    """Leave out the thin long lines of ruled paper, so that they survive erasing."""
    n = max(HEIGHT, 25)
    if ink.shape[1] < 3 * n:
        return ink
    # Lines may be a little tilted or curved, so look for long pieces in a slightly thickened picture.
    long = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1))), cv2.MORPH_OPEN, np.ones((1, n)))
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 1)))
    rules = long & ~cv2.dilate(thick, np.ones((3, 3))) & 1
    if rules.any(0).mean() < 0.35:
        return ink  # strokes of letters, not a line across the text
    left = ink & ~rules & 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 12  # crumbs of the removed line
    keep[0] = False
    out = keep[labels].astype(np.uint8)
    return out if out.sum() > 0.2 * ink.sum() else ink


def smooth(roi, inside, mask):
    """Even backgrounds are described by a simple surface. Returns the filled picture, or None for other backgrounds."""
    free = (inside > 0) & (cv2.dilate(mask, np.ones((3, 3))) == 0)
    ys, xs = np.nonzero(free)
    if len(xs) < 60:
        return None
    step = len(xs) // 4000 + 1
    ys, xs = ys[::step], xs[::step]
    h, w = inside.shape

    def terms(y, x):
        y, x = y / h - 0.5, x / w - 0.5
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    t, px = terms(ys, xs), roi[ys, xs].astype(float)
    good = np.ones(len(xs), bool)
    for _ in range(2):
        c = np.linalg.lstsq(t[good], px[good], rcond=None)[0]
        off = np.abs(t @ c - px).max(1)
        good = off < max(3, 2.5 * np.median(off))
    if np.percentile(off, 90) > 5:
        return None
    yy, xx = np.mgrid[0:h, 0:w]
    return np.clip(np.round(terms(yy, xx) @ c), 0, 255).astype(np.uint8)


class Look:
    """What the old line looks like, measured from its own pixels."""

    def __init__(self, img, quad):
        self.quad = quad
        self.w, self.h = size(quad)
        crop, self.m = rectify(img, pad(quad, 0.1 * self.h), round(HEIGHT * 1.2))
        self.k = crop.shape[0] / (1.2 * self.h)
        back = np.median(crop.reshape(-1, 3), axis=0)
        # Compare with the surroundings, not with one colour: paper is unevenly lit.
        d = cv2.GaussianBlur(distance(crop, back), (3, 3), 0)
        free = (d <= max(10, cv2.threshold(d, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])).astype(np.uint8)
        free = cv2.erode(free, np.ones((5, 5))).astype(np.float32)
        if free.mean() > 0.15:
            weight = cv2.GaussianBlur(free, (0, 0), HEIGHT / 4) + 1e-3
            around = cv2.GaussianBlur(crop * free[..., None], (0, 0), HEIGHT / 4) + back.astype(np.float32) * 1e-3
            d = np.abs(crop - around / weight[..., None]).max(2).clip(0, 255).astype(np.uint8)
        d = cv2.GaussianBlur(d, (3, 3), 0)
        cut, ink = cv2.threshold(d, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        self.ink = None
        if cut >= 10 and ink.mean() < 0.65:
            ink = without_rules(ink)
            near = cv2.dilate(ink, np.ones((7, 7)))
            self.ink, self.loose = ink, (d > max(8, 0.45 * cut)).astype(np.uint8) & near
            far = cv2.dilate(ink, np.ones((5, 5))) == 0
            back = np.median(crop[far], axis=0) if far.sum() > 30 else back
            strong = ink.astype(bool) & (d >= np.percentile(d[ink > 0], 60))
            self.text_colour = colour(crop[strong])
        else:
            self.text_colour = "#000000" if back.mean() > 127 else "#FFFFFF"
        self.back = colour(back[None])
        self.baseline = self.find_baseline()  # below the top of the box, in image pixels
        self.font_size = min(1.35 * self.h, max(0.9 * self.h, self.baseline / CAP))

    def find_baseline(self):
        """The text gets much thinner right below the line it stands on."""
        if self.ink is None:
            return 0.8 * self.h
        rows = self.ink.sum(1).astype(float)
        rows = np.convolve(rows, np.ones(3) / 3, "same")
        step = max(2, round(0.06 * HEIGHT))
        lo, hi = round(0.55 * len(rows)), len(rows) - step
        drop = [rows[y - step:y].mean() - rows[y:y + step].mean() for y in range(lo, hi)]
        return min(self.h, max(0.6 * self.h, (lo + int(np.argmax(drop))) / self.k - 0.1 * self.h))


def bounds(points, shape, extra=2):
    x0, y0 = np.floor(points.min(0)).astype(int) - extra
    x1, y1 = np.ceil(points.max(0)).astype(int) + extra + 1
    return max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)


def erase(img, looks, fill=None):
    """Remove the ink of these lines. With `fill`, the whole boxes get that colour."""
    for look in looks:
        h = look.h
        area = pad(look.quad, 0.1 * h)
        x0, y0, x1, y1 = bounds(area, img.shape, 2 + round(0.3 * h))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        roi, off = img[y0:y1, x0:x1], np.float32([x0, y0])
        inside = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillConvexPoly(inside, np.round(area - off).astype(np.int32), 1)
        if fill:
            roi[inside > 0] = rgb(fill)[::-1]
            continue
        if look.ink is None:
            mask = inside
        else:
            to_image = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ np.linalg.inv(look.m)
            ink = cv2.warpPerspective(look.loose * 255, to_image, (roi.shape[1], roi.shape[0]), flags=cv2.INTER_LINEAR)
            r = max(1, round(0.05 * h))
            mask = cv2.dilate((ink > 60).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            mask &= cv2.dilate(inside, np.ones((3, 3)))
        if not mask.any() or mask.all():
            roi[mask > 0] = rgb(look.back)[::-1]
            continue
        even = smooth(roi, inside, mask)
        if even is not None:
            # Replacing the whole box also removes the compression noise around the letters.
            al = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.0)[..., None] * inside[..., None]
            al = np.maximum(al, mask[..., None])
            roi[:] = np.round(roi * (1 - al) + even * al).astype(np.uint8)
            continue
        # Filling in large letters pixel by pixel is slow and no better than at a smaller scale.
        k = min(1.0, 48 / h)
        if k < 1:
            small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            m = cv2.dilate(cv2.resize(mask, small.shape[1::-1], interpolation=cv2.INTER_AREA), np.ones((3, 3)))
            m = np.maximum(m, (cv2.resize(mask.astype(np.float32), small.shape[1::-1], interpolation=cv2.INTER_AREA) > 0).astype(np.uint8))
            done = cv2.resize(cv2.inpaint(small, m, 3, cv2.INPAINT_TELEA), roi.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        else:
            done = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
        roi[mask > 0] = done[mask > 0]


def shared_edges(quads):
    """Stretch the lines of a paragraph along their own direction so that they all start and end together."""
    out = []
    for q in quads:
        w = size(q)[0]
        u = (q[1] - q[0]) / max(1e-6, float(np.linalg.norm(q[1] - q[0])))
        left = min(0.0, min(float((p[[0, 3]].mean(0) - q[[0, 3]].mean(0)) @ u) for p in quads))
        right = max(w, max(float((p[[1, 2]].mean(0) - q[[0, 3]].mean(0)) @ u) for p in quads))
        out.append(np.stack([q[0] + u * left, q[0] + u * right, q[3] + u * right, q[3] + u * left]).astype(np.float32))
    return out


def across(quads):
    """Unit vectors along and across lines at their middle angle, and where each line's centre lies across."""
    a = math.radians(float(np.median([angle(q) for q in quads])))
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return u, v, np.array([q.mean(0) @ v for q in quads])


def uneven(quads):
    """Handwriting: boxes of very different height or angle, although the lines are alike."""
    if len(quads) < 3:
        return False
    h = np.array([size(q)[1] for q in quads])
    a = np.array([angle_diff(angle(q), angle(quads[0])) for q in quads])
    mid = across(quads)[2]
    # In a photo taken from the side the angle changes steadily from line to line; that is not handwriting.
    off = np.abs(a - np.polyval(np.polyfit(mid, a, 1), mid)).max() if np.ptp(mid) > 1 else 0.0
    return bool(h.max() > 1.5 * np.median(h) or off > 2 or h.max() > 1.25 * np.median(np.abs(np.diff(mid))))


def ruled(quads, shape):
    """The same number of lines as clean writing lines: one angle, one height, equal steps, one right and one left edge."""
    u, v, mid = across(quads)
    n = np.arange(len(quads))
    steps = [(mid[j] - mid[i]) / (j - i) for i in n for j in n[i + 1:]]
    step = float(np.median(steps))
    if step <= 0:
        return quads
    start = float(np.median(mid - step * n))
    ends = np.array([[(q @ u).min(), (q @ u).max()] for q in quads])
    left, right = float(np.percentile(ends[:, 0], 20)), float(np.percentile(ends[:, 1], 80))
    h, edge = 0.9 * step, 0.02 * shape[1]
    out = []
    for i in n:
        y = start + step * i
        # keep a margin to the border of the picture
        x0, x1 = left, right
        if abs(u[0]) > 0.7:
            to_x = lambda x: (x * u + y * v)[0]
            x0 += max(0.0, edge - to_x(x0)) / u[0] if u[0] > 0 else 0.0
            x1 -= max(0.0, to_x(x1) - (shape[1] - edge)) / u[0] if u[0] > 0 else 0.0
        out.append(np.float32([x * u + (y + d * h) * v for x, d in ((x0, -.5), (x1, -.5), (x1, .5), (x0, .5))]))
    return out


def paper(img, quads):
    """Cover handwriting with the paper around it. Letter by letter it would leave smudges on ruled lines."""
    region = np.zeros(img.shape[:2], np.uint8)
    for q in quads:
        cv2.fillConvexPoly(region, np.round(pad(q, 0.12 * size(q)[1])).astype(np.int32), 1)
    h = float(np.median([size(q)[1] for q in quads]))
    x0, y0, x1, y1 = bounds(np.concatenate(quads), img.shape, round(h))
    roi, region = img[y0:y1, x0:x1], region[y0:y1, x0:x1]
    k = min(1.0, 24 / h)
    small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    flat = cv2.medianBlur(small, 31)
    # Ink and rules stand out from the paper around them; leave them out of the average.
    off = np.abs(small.astype(np.int16) - flat).max(2)
    free = (off <= max(6, np.median(off) * 1.5)).astype(np.float32)
    weight = cv2.GaussianBlur(free, (0, 0), 12) + 1e-3
    even = (cv2.GaussianBlur(small * free[..., None], (0, 0), 12) + flat * 1e-3) / weight[..., None]
    even = cv2.resize(even, roi.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    grain = roi - cv2.GaussianBlur(roi, (0, 0), 2).astype(np.float32)
    even += np.random.default_rng(0).normal(0, min(3.0, float(np.median(np.abs(grain))) * 1.5), roi.shape[:2])[..., None]
    al = cv2.GaussianBlur(region.astype(np.float32), (0, 0), max(1.0, 0.06 * h))[..., None]
    al = np.maximum(al, cv2.erode(region, np.ones((3, 3)))[..., None])
    roi[:] = np.clip(np.round(roi * (1 - al) + even * al), 0, 255).astype(np.uint8)


def readable(text, back, least):
    """The same colour, darker (on light) or lighter (on dark) until its contrast is at least this."""
    def light(c):
        c = [x / 255 for x in c]
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    t, b = np.array(rgb(text), float), light(rgb(back))
    goal = 0.0 if b > 0.18 else 255.0
    for k in np.linspace(0, 1, 21):
        c = t + (goal - t) * k
        a = light(c)
        if (max(a, b) + 0.05) / (min(a, b) + 0.05) >= least:
            break
    return "#%02X%02X%02X" % tuple(int(round(x)) for x in c)


def wrap(words, widths, measure, space):
    """Greedy line breaking. None when the words do not fit."""
    lines, i = [], 0
    for room in widths:
        line, used = [], 0.0
        while i < len(words):
            w = measure(words[i])
            if line and used + space + w > room or not line and w > room:
                break
            used += w + (space if line else 0)
            line.append(words[i])
            i += 1
        if not line and i < len(words):
            return None
        lines.append(" ".join(line))
        if i == len(words):
            return lines
    return None


def fit(text, widths, start, weight, direction):
    """(font size, lines, status)"""
    words = text.split()
    probe = font(100, weight)
    cache = {}

    def unit(w):
        if w not in cache:
            cache[w] = probe.getlength(w, direction=direction) / 100
        return cache[w]
    gap = probe.getlength(" ") / 100

    def attempt(s):
        got = wrap(words, [w * 1.02 for w in widths], lambda w: unit(w) * s, gap * s)
        return got
    got = attempt(start)
    if got:
        return start, got, "ok"
    lo, hi = min(MIN_SIZE, start), start
    if not attempt(lo):
        # Even the smallest size is too long: spread the words evenly and let them stick out.
        n = max(1, math.ceil(len(words) / len(widths)))
        return lo, [" ".join(words[i:i + n]) for i in range(0, len(words), n)], "overflow"
    while hi - lo > max(0.1, 0.005 * hi):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if attempt(mid) else (lo, mid)
    return lo, attempt(lo), "shrunk"


def write(img, quad, baseline, text, px, colour_, weight, direction, align, slant, underline):
    """Draw one line so that it stands on `baseline` (pixels below the top edge of quad)."""
    w, h = size(quad)
    scale = max(1.0, min(3.0, 160 / px))  # draw larger, then reduce: smoother edges
    f = font(px * scale, weight)
    length = f.getlength(text, direction=direction)
    m = 0.7 * px * scale  # room for letters reaching out of their box
    room = w * scale
    right = (direction == "rtl") == (align == "start")
    x = (room - length) / 2 if align == "center" else room - length if right else 0.0
    lw, lh = math.ceil(max(room, length) + 2 * m), math.ceil(2.4 * px * scale)
    x0 = m + min(0.0, x)
    base = 1.45 * px * scale
    layer = Image.new("L", (lw, lh), 0)
    d = ImageDraw.Draw(layer)
    start = m + x - min(0.0, x)
    d.text((start, base), text, font=f, fill=255, anchor="ls", direction=direction)
    if underline:
        t = (0.09 if weight >= 600 else 0.06) * px * scale
        d.rectangle((start, base + 0.13 * px * scale, start + length, base + 0.13 * px * scale + t), fill=255)
    a = np.asarray(layer)
    # layer -> upright line -> photo
    shear = math.tan(math.radians(slant))
    to_line = np.array([[1 / scale, -shear / scale, (-m + min(0.0, x)) / scale + shear * base / scale],
                        [0, 1 / scale, baseline - base / scale], [0, 0, 1]])
    to_photo = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad)) @ to_line
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [lw, 0], [lw, lh], [0, lh]]]), to_photo)[0]
    bx0, by0, bx1, by1 = bounds(corners, img.shape)
    if bx1 <= bx0 or by1 <= by0:
        return
    shift = np.array([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]], float)
    if scale > 1.5:
        a = cv2.GaussianBlur(a, (0, 0), 0.32 * scale)
    al = cv2.warpPerspective(a, shift @ to_photo, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    roi = img[by0:by1, bx0:bx1]
    roi[:] = np.round(roi * (1 - al) + np.float32(rgb(colour_)[::-1]) * al).astype(np.uint8)


def render(img, items, check=lambda: None):
    """Change img in place. Each item: id, quads (lines, top to bottom), text, direction, align, style (plain values), override.
    Returns the per-item results."""
    prepared = []
    for it in items:
        check()
        looks = [Look(img, q) for q in it["quads"]]
        prepared.append((it, looks))
    for it, looks in prepared:  # erase everything first, so new text is never erased again
        check()
        fill, quads = it["override"].get("background_color"), [x.quad for x in looks]
        if fill is None and uneven(quads):
            paper(img, quads)
        else:
            erase(img, looks, fill)
    out = []
    for it, looks in prepared:
        check()
        missing = sorted({c for c in it["text"] if not has_glyph(c)})
        text = " ".join("".join(c for c in it["text"] if c not in missing).split())
        if not text:
            out.append({"id": it["id"], "status": "erased", "font_size_px": None, "missing_glyphs": missing})
            continue
        style, override = it["style"], it["override"]

        def pick(key, default):
            v = override.get(key)
            v = style.get(key) if v is None else v
            return default if v is None else v
        first = looks[0]
        loose = uneven([x.quad for x in looks])
        px = float(pick("font_size_px", float(np.median([x.font_size for x in looks]))))
        if loose:
            quads = ruled([x.quad for x in looks], img.shape)
            if override.get("font_size_px") is None:  # the heights of the boxes say little here, their distance does
                px = min(float(np.median([x.font_size for x in looks])), 0.72 * size(quads[0])[1] / 0.9)
        elif len(looks) > 1 and override.get("font_size_px") is None:
            mid = [x.quad.mean(0) for x in looks]
            down = (first.quad[3] - first.quad[0]) / max(1e-6, first.h)
            pitch = float(np.median([(b - a) @ down for a, b in zip(mid, mid[1:])]))
            px = min(px, max(MIN_SIZE, 0.8 * pitch)) if pitch > 0 else px  # lines must not touch
        weight = 700 if pick("bold", False) else 400
        slant = 0.0
        if pick("italic", False):
            slant = style.get("slant_deg") or 12.0
            slant = slant if 5 <= abs(slant) <= 30 else 12.0
        direction = it["direction"] if it["direction"] != "auto" else base_direction(text)
        if not loose:
            quads = shared_edges([x.quad for x in looks]) if len(looks) > 1 else [first.quad]
        got, lines, status = fit(text, [size(q)[0] for q in quads], px, weight, direction)
        ink = override.get("text_color")
        if ink is None:
            ink = readable(pick("text_color", first.text_colour), first.back, 7 if loose else 3)
        for q, look, line in zip(quads, looks, lines):
            if line and loose:
                write(img, q, size(q)[1] / 2 + 0.33 * got, line, got, ink, weight, direction, it["align"], slant, pick("underline", False))
            elif line:
                # Smaller text keeps the middle of the old line, not its baseline.
                write(img, q, look.baseline - 0.35 * max(0.0, px - got), line, got, ink,
                      weight, direction, it["align"], slant, pick("underline", False))
        out.append({"id": it["id"], "status": status, "font_size_px": round(got, 1),
                    "missing_glyphs": missing})
    return out

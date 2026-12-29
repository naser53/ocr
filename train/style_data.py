"""Synthetic Latin lines labelled serif / sans / handwriting, for the font category model."""
import glob
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lines_data import LATIN_WORDS, STRIDE

H, MAXW = 40, 480
CLASSES = ("SERIF", "SANS_SERIF", "HANDWRITING")
HELD_OUT = {"arimo", "roboto", "lato", "tinos", "lora", "ptserif", "caveat", "kalam", "patrickhand", "homemadeapple"}


def load_font(path, size, weight):
    f = ImageFont.truetype(path, size)
    try:
        f.set_variation_by_axes([min(max(weight, a["minimum"]), a["maximum"]) if b"eight" in a["name"] else a["default"]
                                 for a in f.get_variation_axes()])
    except OSError:
        pass
    return f


def families(folder, held_out):
    """{class index: {family: [files]}}; file names are family@CATEGORY@File.ttf"""
    out = {i: {} for i in range(3)}
    for p in sorted(glob.glob(folder + "/*.ttf")):
        fam, cat, _ = os.path.basename(p).split("@")
        if (fam in HELD_OUT) == held_out:
            out[CLASSES.index(cat)].setdefault(fam, []).append(p)
    return out


def words(rng):
    n, out = rng.randint(1, 6), []
    for _ in range(n):
        w = rng.choice(LATIN_WORDS) if rng.random() < 0.85 else str(rng.randint(0, 99999))
        out.append(rng.choice([w, w, w, w.capitalize(), w.upper()]) + rng.choice(["", "", "", "", ",", "."]))
    return " ".join(out)


def make(fams, rng):
    c = rng.randrange(3)
    path = rng.choice(fams[c][rng.choice(list(fams[c]))])
    f = load_font(path, 64, rng.choice([400, 400, 400, 500, 600, 700, 800]))
    t = words(rng)
    im = Image.new("L", (int(f.getlength(t)) + 200, 260), 0)
    ImageDraw.Draw(im).text((100, 160), t, font=f, fill=255, anchor="ls")
    a = np.asarray(im)
    if rng.random() < 0.6:
        s = np.random.default_rng(rng.getrandbits(32))
        dy, dx = (cv2.GaussianBlur(s.uniform(-1, 1, a.shape).astype(np.float32), (0, 0), 12) * 12 * rng.uniform(0, 1.5) for _ in "yx")
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
        a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        a = cv2.warpAffine(a, cv2.getRotationMatrix2D((a.shape[1] / 2, 130), rng.uniform(-0.8, 0.8), 1), a.shape[::-1])
    ys, xs = np.nonzero(a > 60)
    if len(xs) < 50:
        return None
    h = np.ptp(ys) + 1
    m = [int(h * rng.uniform(0.05, 0.25)) for _ in range(4)]
    a = a[max(0, ys.min() - m[0]):ys.max() + 1 + m[1], max(0, xs.min() - m[2]):xs.max() + 1 + m[3]]
    if rng.random() < 0.5:  # small or blurry source
        r = rng.uniform(13, 40) / a.shape[0]
        a = cv2.resize(a, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    w = int(a.shape[1] * H / a.shape[0] * rng.uniform(0.92, 1.08))
    if w < 24:
        return None
    al = cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if w > MAXW:
        x = rng.randrange(w - MAXW)
        al = al[:, x:x + MAXW]
    w = al.shape[1]
    lo, hi = rng.uniform(0, 120), rng.uniform(150, 255)
    fg, bg = (lo, hi) if rng.random() < 0.75 else (hi, lo)
    back = np.full((H, w), bg, np.float32) + np.linspace(-1, 1, w)[None] * rng.uniform(-20, 20)
    if rng.random() < 0.25:  # ruled paper is not a sign of handwriting on its own
        y = rng.randrange(H)
        back[y:y + rng.choice([1, 2])] += rng.uniform(-50, 50)
    img = back * (1 - al) + fg * al
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    img += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 12), img.shape)
    img = img.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [1, rng.randint(35, 90)])[1], 0)
    return img, np.full((w + STRIDE - 1) // STRIDE, c, np.int8), []


def _chunk(args):
    folder, seed, n, held = args
    cv2.setNumThreads(1)
    rng, fams, out = random.Random(seed), families(folder, held), []
    while len(out) < n:
        s = make(fams, rng)
        if s:
            out.append(s)
    return out


def dataset(folder, n, seed, held_out=False, procs=4):
    from multiprocessing import get_context
    with get_context("spawn").Pool(procs) as p:
        parts = p.map(_chunk, [(folder, seed * 100000 + i, 250, held_out) for i in range(n // 250)], chunksize=1)
    return [s for part in parts for s in part]

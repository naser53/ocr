"""Minimal PP-OCRv5 pipeline on ONNX Runtime (CPU), used for the stage 2 benchmark."""
import math
import re

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def session(path, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.enable_cpu_mem_arena = False  # sizes vary per image; the arena only grows
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def order_quad(p):
    """Corners TL, TR, BR, BL with the text along the long side, angle in (-90, 90]."""
    p = np.asarray(p, np.float32)
    if cv2.contourArea(p, oriented=True) < 0:  # clockwise on screen (y points down)
        p = p[::-1]
    if np.linalg.norm(p[0] - p[1]) < np.linalg.norm(p[1] - p[2]):
        p = np.roll(p, -1, 0)
    return p if -90 < angle(p) <= 90 else np.roll(p, 2, 0)


def angle(q):
    return math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))


def size(q):
    return (np.linalg.norm(q[0] - q[1]) + np.linalg.norm(q[3] - q[2])) / 2, \
        (np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2


def pad(q, d):
    """Move every side outwards by d pixels."""
    u, v = (q[1] - q[0]) / max(1e-6, np.linalg.norm(q[1] - q[0])), (q[3] - q[0]) / max(1e-6, np.linalg.norm(q[3] - q[0]))
    return (q + d * np.stack([-u - v, u - v, u + v, v - u])).astype(np.float32)


def rectify(img, q, height=None):
    """Upright crop of q and the matrix that maps image points to it."""
    w, h = size(q)
    k = (height or h) / max(h, 1)
    w, h = max(1, round(w * k)), max(1, round(h * k))
    m = cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), m


def refine(img, q):
    """Fit q to the ink: exact angle from the row profile, then the tight box."""
    crop, m = rectify(img, q, 96)
    g = cv2.GaussianBlur(crop, (3, 3), 0).astype(np.int16)
    d = np.abs(g - np.median(g.reshape(-1, 3), axis=0)).max(2).clip(0, 255).astype(np.uint8)
    t, ink = cv2.threshold(d, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if t < 12 or not 0.01 < ink.mean() < 0.6:
        return q
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] < 14
    ink[small[lab]] = 0
    ys, xs = np.nonzero(ink)
    if len(xs) < 50:
        return q
    cx = crop.shape[1] / 2

    def sharp(a):
        y = ys - math.tan(math.radians(a)) * (xs - cx)
        hist = np.bincount((y + 60).clip(0, 250).round().astype(int), minlength=252).astype(float)
        return (np.diff(np.convolve(hist, [0.25, 0.5, 0.25])) ** 2).sum()

    a = 0.0
    if crop.shape[1] > 2 * crop.shape[0]:  # too short to measure an angle otherwise
        a = max(np.arange(-3, 3.01, 0.25), key=sharp)
        a = max(np.arange(a - 0.25, a + 0.26, 0.05), key=sharp)
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    u, v = xs * c + ys * s, ys * c - xs * s
    x0, x1, y0, y1 = u.min(), u.max() + 1, v.min(), v.max() + 1
    box = np.float32([[x * c - y * s, x * s + y * c] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    return cv2.perspectiveTransform(box[None], np.linalg.inv(m))[0]


def visual_to_logical(t):
    """The Arabic model emits characters left to right as seen; reverse, keeping LTR runs."""
    return "".join(reversed(re.findall(r"[a-zA-Z0-9۰-۹٠-٩ :*./%+-]+|.", t, re.S)))


class PPOCR:
    def __init__(self, det, rec, chars, threads=1, max_side=1280, stretch=1.6, unclip=1.5, margin=0.15,
                 latin=None, latin_chars=None, min_conf=0.4):
        self.det, self.rec = session(det, threads), session(rec, threads)
        self.chars = self.load_chars(chars)
        # Optional second reader for lines that turn out to be Latin.
        self.latin = (session(latin, threads), self.load_chars(latin_chars)) if latin else None
        self.min_conf = min_conf
        self.max_side, self.stretch, self.unclip, self.margin = max_side, stretch, unclip, margin

    @staticmethod
    def load_chars(path):
        return [""] + open(path, encoding="utf-8").read().rstrip("\n").split("\n") + [" "]

    def detect(self, img, thresh=0.3, box_thresh=0.6):
        h, w = img.shape[:2]
        r = min(1.0, self.max_side / max(h, w))
        nh, nw = (max(32, round(x * r / 32) * 32) for x in (h, w))
        x = (cv2.resize(img, (nw, nh)).astype(np.float32) / 255 - MEAN) / STD
        prob = self.det.run(None, {"x": x.transpose(2, 0, 1)[None]})[0][0, 0]
        cs, _ = cv2.findContours((prob > thresh).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < 3:
                continue
            m = np.zeros(prob.shape, np.uint8)
            cv2.fillPoly(m, [c], 1)
            if cv2.mean(prob, m)[0] < box_thresh:
                continue
            q = cv2.boxPoints(rect)
            off = pyclipper.PyclipperOffset()
            off.AddPath(q.round().astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            grown = off.Execute(rect[1][0] * rect[1][1] * self.unclip / (2 * sum(rect[1])))
            if grown:
                q = cv2.boxPoints(cv2.minAreaRect(np.array(grown[0], np.float32)))
                out.append(order_quad(q) * [w / nw, h / nh])
        return out

    def find(self, img, min_skew=3.0):
        """Refined quads in image coordinates. A skewed page is detected again after straightening it."""
        quads = [refine(img, q) for q in self.detect(img)]
        long = sorted((angle(q), size(q)[0]) for q in quads if size(q)[0] > 2.5 * size(q)[1])
        if not long:
            return quads
        a, w = np.array(long).T
        near = [w[np.abs((a - x + 90) % 180 - 90) < 5].sum() for x in a]
        skew = float(a[int(np.argmax(near))])
        # Lines at unrelated angles have no common skew: keep what the first pass found.
        if abs(skew) < min_skew or max(near) < 0.6 * w.sum():
            return quads
        h, wd = img.shape[:2]
        m = cv2.getRotationMatrix2D((wd / 2, h / 2), skew, 1)
        c, s = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = math.ceil(wd * c + h * s), math.ceil(wd * s + h * c)
        m[:, 2] += (nw - wd) / 2, (nh - h) / 2
        flat = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inv = cv2.invertAffineTransform(m)
        # A box must sit mostly inside the real image, not in the added border.
        out = []
        for q in self.detect(flat):
            q = cv2.transform(refine(flat, q)[None], inv)[0]
            if 0 <= q[:, 0].mean() < wd and 0 <= q[:, 1].mean() < h:
                out.append(q)
        return out

    def recognize(self, img, q):
        """Read the text inside q; q must already be the right way up."""
        crop, _ = rectify(img, pad(q, self.margin * size(q)[1]))
        h, w = crop.shape[:2]
        tw = max(48, math.ceil(48 * w / h * self.stretch))
        x = cv2.resize(crop, (tw, 48)).astype(np.float32) / 127.5 - 1
        if tw < 320:
            x = cv2.copyMakeBorder(x, 0, 0, 0, 320 - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        x = x.transpose(2, 0, 1)[None]
        text, conf = self.read(self.rec, self.chars, x)
        if self.latin:
            ar = sum("\u0600" <= c <= "\u06ff" for c in text)
            if sum(c.isascii() and c.isalpha() for c in text) > ar:
                t, c = self.read(*self.latin, x)
                if c > conf - 0.1:
                    return t, c
        return visual_to_logical(text), conf

    @staticmethod
    def read(model, chars, x):
        p = model.run(None, {"x": x})[0][0]
        ids, conf = p.argmax(1), p.max(1)
        keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
        return "".join(chars[i] for i in ids[keep]), float(conf[keep].mean()) if keep.any() else 0.0

    def __call__(self, img):
        quads = self.find(img)
        # Boxes that are nearly square take their direction from the long ones.
        long = [q for q in quads if size(q)[0] > 2 * size(q)[1]]
        if long:
            ref = angle(max(long, key=lambda q: size(q)[0]))
            quads = [q if size(q)[0] > 1.5 * size(q)[1] else
                     min((np.roll(q, k, 0) for k in range(4)), key=lambda r: abs((angle(r) - ref + 180) % 360 - 180))
                     for q in quads]

        # Upright or upside down? Read the longest lines both ways, then trust the majority.
        def both(q):
            f = np.roll(q, 2, 0)
            return (q, *self.recognize(img, q)), (f, *self.recognize(img, f))

        order = sorted(range(len(quads)), key=lambda i: -size(quads[i])[0])
        out, votes = {}, 0.0
        for i in order[:3]:
            a, b = both(quads[i])
            votes += a[2] - b[2]
            out[i] = (a, b)
        flip = votes < 0
        for i, q in enumerate(quads):
            if i in out:
                a, b = out[i]
            else:
                f = np.roll(q, 2, 0) if flip else q
                a = (f, *self.recognize(img, f))
                if a[2] >= 0.8:
                    out[i] = a
                    continue
                f = np.roll(f, 2, 0)
                b = (f, *self.recognize(img, f))
                out[i] = b if b[2] > a[2] + 0.1 else a
                continue
            if flip:
                a, b = b, a
            out[i] = b if b[2] > a[2] + 0.1 else a
        res = [out[i] for i in range(len(quads)) if out[i][2] >= self.min_conf and out[i][1].strip()]
        if not res:
            return res
        # Reading order: down the page as seen with the text upright.
        r = math.radians(angle(max((x[0] for x in res), key=lambda q: size(q)[0])))
        return sorted(res, key=lambda x: float(x[0].mean(0) @ [-math.sin(r), math.cos(r)]))

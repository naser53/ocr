"""PP-OCRv5 mobile models on ONNX Runtime, CPU only.

Four small models: `det` finds text, `ar` reads Persian/Arabic, `en` reads Latin text, and `script` (trained in
train/) tells which parts of a line are Persian, Latin or Persian digits, and reads those digits.
"""
import math
import os
import re

import cv2
import numpy as np
import onnxruntime as ort

from .. import layout
from ..geometry import (angle, angle_diff, ink_mask, order_quad, pad, part, rectify, refine, set_angle, size, turned)
from ..text import clean, is_arabic, arabic_votes
from .base import Line, Word

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
GAP, FA, LATIN, DIGIT = range(4)
DIGITS = [""] + list("۰۱۲۳۴۵۶۷۸۹/:.,-%")
LTR_RUN = re.compile(r"[a-zA-Z0-9۰-۹٠-٩](?:[a-zA-Z0-9۰-۹٠-٩ :*./%+_@-]*[a-zA-Z0-9۰-۹٠-٩%])?|.", re.S)
MIRROR = str.maketrans("()[]{}«»<>", ")(][}{»«><")


def session(path, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.enable_cpu_mem_arena = False  # line widths differ, and the arena would only grow
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def load_chars(path):
    with open(path, encoding="utf-8") as f:
        return [""] + f.read().rstrip("\n").split("\n") + [" "]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def logical(chars):
    """Left-to-right characters, as seen, to typing order for a right-to-left line. LTR runs stay as they are."""
    runs = [chars[m.start():m.end()] for m in LTR_RUN.finditer("".join(c[0] for c in chars))]
    return [c for r in reversed(runs) for c in r]


class PPOCR:
    name, model = "paddle", "PP-OCRv5-mobile"

    def __init__(self, models, threads=1, max_side=1280, min_conf=0.5):
        p = lambda n: os.path.join(models, n)
        self.det = session(p("det.onnx"), threads)
        self.ar, self.ar_chars = session(p("ar.onnx"), threads), load_chars(p("ar.txt"))
        self.en, self.en_chars = session(p("en.onnx"), threads), load_chars(p("en.txt"))
        self.script = session(p("script.onnx"), threads)
        self.max_side, self.min_conf = max_side, min_conf

    # ---- finding text ----

    def detect(self, img, thresh=0.3, box_thresh=0.6, unclip=1.5):
        h, w = img.shape[:2]
        r = min(1.0, self.max_side / max(h, w))
        nh, nw = (max(32, round(x * r / 32) * 32) for x in (h, w))
        x = (cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR).astype(np.float32) / 255
             - MEAN) / STD
        prob = self.det.run(None, {"x": x.transpose(2, 0, 1)[None]})[0][0, 0]
        cs, _ = cv2.findContours((prob > thresh).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < 3:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            m = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(m, [c - [bx, by]], 1)
            if cv2.mean(prob[by:by + bh, bx:bx + bw], m)[0] < box_thresh:
                continue
            grow = rect[1][0] * rect[1][1] * unclip / (2 * sum(rect[1]))
            q = cv2.boxPoints((rect[0], (rect[1][0] + 2 * grow, rect[1][1] + 2 * grow), rect[2]))
            out.append(order_quad(q * [w / nw, h / nh]))
        return out

    def boxes(self, img):
        """Tight line boxes. A skewed page is searched a second time after straightening it."""
        quads = [refine(img, q) for q in self.detect(img)]
        long = [q for q in quads if size(q)[0] > 2.5 * size(q)[1]]
        if not long:
            return quads
        a, w = np.array([angle(q) for q in long]), np.array([size(q)[0] for q in long])
        near = [w[np.abs((a - x + 90) % 180 - 90) < 5].sum() for x in a]
        skew = float(a[int(np.argmax(near))])
        # Lines at unrelated angles have no common skew: keep what the first search found.
        if abs(skew) < 3 or max(near) < 0.6 * w.sum():
            return quads
        h, wd = img.shape[:2]
        k = min(1.0, 2.0 * self.max_side / max(h, wd))  # no need to turn more pixels than the search uses
        m = cv2.getRotationMatrix2D((wd / 2, h / 2), skew, k)
        c, s = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = math.ceil(wd * c + h * s), math.ceil(wd * s + h * c)
        m[:, 2] += (nw - wd) / 2, (nh - h) / 2
        flat = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inv = cv2.invertAffineTransform(m)
        out = []
        for q in self.detect(flat):
            q = cv2.transform(refine(flat, q)[None], inv)[0]
            if 0 <= q[:, 0].mean() < wd and 0 <= q[:, 1].mean() < h:  # not in the added border
                out.append(q)
        return out

    def lines(self, img):
        """[(quad, pieces)] with angles agreed between neighbours and pieces of a line joined."""
        quads = self.boxes(img)
        long = [q for q in quads if size(q)[0] > 4 * size(q)[1]]
        if long:
            ref = layout.main_angle(long)
            agree = sum(abs(angle_diff(angle(q), ref)) < 2 for q in long)
            for i, q in enumerate(quads):
                w, h = size(q)
                if w <= 1.5 * h:  # nearly square: the long side says nothing about the direction
                    q = min((np.roll(q, k, 0) for k in range(4)), key=lambda r: abs(angle_diff(angle(r), ref)))
                d = abs(angle_diff(angle(q), ref))
                if w < 6 * h and agree >= 3 and 0.1 < d < (12 if w < 2.5 * h else 4):
                    q = set_angle(img, q, ref)
                quads[i] = q
        return layout.merge_fragments(quads)

    # ---- reading ----

    def ctc(self, model, chars, crop, stretch):
        """[(char, confidence, position 0..1)] from left to right as seen."""
        h, w = crop.shape[:2]
        tw = min(4000, max(24, math.ceil(48 * w / h * stretch)))
        x = cv2.resize(crop, (tw, 48)).astype(np.float32) / 127.5 - 1
        full = max(tw, 160)
        if full > tw:
            x = cv2.copyMakeBorder(x, 0, 0, 0, full - tw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        p = model.run(None, {"x": x.transpose(2, 0, 1)[None]})[0][0]
        ids, conf = p.argmax(1), p.max(1)
        keep = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
        k = full / tw / len(ids)
        return [(chars[ids[t]], float(conf[t]), min(1.0, (t + 0.5) * k)) for t in keep]

    def read_ar(self, crop):
        return self.ctc(self.ar, self.ar_chars, crop, 1.6)

    def read_en(self, crop):
        """Print is fine without stretching; hard text gets a second, wider look."""
        a = self.ctc(self.en, self.en_chars, crop, 1.0)
        if mean_conf(a) > 0.93:
            return a
        b = self.ctc(self.en, self.en_chars, crop, 1.6)
        return b if mean_conf(b) >= mean_conf(a) - 0.03 else a

    def scripts(self, crop):
        """Pieces of the line as [(kind, start, end, digits)], positions 0..1, and how sure the model is."""
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        w = max(16, round(g.shape[1] * 40 / g.shape[0]))
        g = cv2.resize(g, (w, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
        y = self.script.run(None, {"x": ((g - g.mean()) / (g.std() + 8))[None, None]})[0][0]
        p, dig = softmax(y[:, :4]), softmax(y[:, 4:])
        kind = p.argmax(1)
        runs = []
        for t, k in enumerate(kind):
            if k == GAP:
                continue
            if runs and runs[-1][0] == k:
                runs[-1][2] = t + 1
            else:
                runs.append([k, t, t + 1])
        # Very short pieces are noise at the border between two scripts.
        while len(runs) > 1:
            i = min(range(len(runs)), key=lambda i: runs[i][2] - runs[i][1])
            if runs[i][2] - runs[i][1] >= 3:
                break
            del runs[i]
            i = max(1, i)
            if i < len(runs) and runs[i][0] == runs[i - 1][0]:
                runs[i - 1][2] = runs.pop(i)[2]
        ids, conf = dig.argmax(1), dig.max(1)
        ids = np.where(np.r_[True, ids[1:] != ids[:-1]], ids, 0)
        n, out = len(kind), []
        for i, (k, a, b) in enumerate(runs):
            lo = (runs[i - 1][2] + a) // 2 if i else 0
            hi = (b + runs[i + 1][1] + 1) // 2 if i + 1 < len(runs) else n
            d = [(DIGITS[ids[t]], float(conf[t]), (t + 0.5) / n) for t in range(lo, hi) if ids[t]] if k == DIGIT else None
            out.append((k, a / n, b / n, d))
        sure = float(p.max(1)[kind != GAP].mean()) if (kind != GAP).any() else 0.0
        return out, sure

    def read(self, img, quad):
        """Characters of an upright line in typing order as [(char, confidence, position)], and the crop."""
        h = size(quad)[1]
        crop, _ = rectify(img, pad(quad, 0.15 * h), 48 if h > 48 else None)
        runs, sure = self.scripts(crop)
        kinds = {r[0] for r in runs}
        options = []  # (score, characters)
        if kinds == {DIGIT} and sure > 0.8:
            got = runs[0][3]
            if mean_conf(got) > 0.85:
                return got, crop
        latin = sum(r[2] - r[1] for r in runs if r[0] == LATIN) / max(1e-6, sum(r[2] - r[1] for r in runs))
        if len(kinds) > 1 and FA in kinds and sure > 0.8:
            got = self.read_mixed(crop, runs)
            if got and latin < 0.5 and mean_conf(got) > 0.85:
                return got, crop
            if got:
                options.append((mean_conf(got) + 0.05, got))
        if latin >= 0.5:
            got = self.read_en(crop)
            if latin == 1 and sure > 0.9 and mean_conf(got) > 0.8:
                return got, crop
            options.append((mean_conf(got) + 0.1, got))
        got = self.read_ar(crop)
        options.append((mean_conf(got), logical(got)))
        ar = sum(is_arabic(c[0]) for c in got)
        if latin < 0.5 and sum(c[0].isascii() and c[0].isalpha() for c in got) >= ar:
            alt = self.read_en(crop)
            options.append((mean_conf(alt) + 0.1, alt))
        return max(options, key=lambda o: o[0])[1], crop

    def read_mixed(self, crop, runs):
        """Read each script with its own model, then put the pieces in typing order.
        Empty when a piece called Persian does not read as Persian."""
        ink = ink_mask(crop)
        col = ink.any(0) if ink is not None else None
        w, h = crop.shape[1], crop.shape[0]
        cuts, wide = [0.0], [False]
        for r, s in zip(runs, runs[1:]):
            c, gap = empty_middle(col, int(r[2] * w) - h // 4, int(s[1] * w) + h // 4, int((r[2] + s[1]) / 2 * w))
            cuts.append(c / w)
            wide.append(gap > 0.1 * h)
        cuts.append(1.0)
        pieces = []
        for i, (k, _, _, digits) in enumerate(runs):
            a, b = cuts[i], cuts[i + 1]
            if k != DIGIT:
                sub = crop[:, int(a * w):max(int(a * w) + 4, int(b * w))]
                got = logical(self.read_ar(sub)) if k == FA else self.read_en(sub)
                digits = [(c, p, a + x * (b - a)) for c, p, x in got]
                while digits and digits[0][0] == " ":
                    digits.pop(0)
                while digits and digits[-1][0] == " ":
                    digits.pop()
                if k == FA and any(c[0].isalnum() for c in digits) and not any(is_arabic(c[0]) for c in digits):
                    return []
            pieces.append((k, digits, a, wide[i]))
        # Right to left, except that neighbouring Latin and number pieces run left to right together.
        order, i = [], len(pieces) - 1
        while i >= 0:
            j = i
            if pieces[i][0] != FA:
                while j > 0 and pieces[j - 1][0] != FA:
                    j -= 1
            order.append(range(j, i + 1))
            i = j - 1
        out = []
        for g in order:
            for n, i in enumerate(g):
                if out and pieces[i][1]:
                    space = pieces[i][3] if n else pieces[g[-1] + 1][3]
                    if space:
                        out.append((" ", 1.0, pieces[i][2]))
                out += pieces[i][1]
        return out

    def upside_down(self, img, quads):
        """Read a slice of the longest lines both ways."""
        vote = 0.0
        for q in sorted(quads, key=lambda q: -size(q)[0])[:3]:
            w, h = size(q)
            f = min(1.0, 9 * h / max(w, 1))
            s = part(q, 0.5 - f / 2, 0.5 + f / 2)
            c = [mean_conf(self.ctc(self.ar, self.ar_chars, rectify(img, pad(x, 0.15 * h), 48)[0], 1.6)) for x in (s, turned(s))]
            vote += c[0] - c[1]
        return vote < 0

    def __call__(self, img, words=True, merge=True, check=lambda: None):
        found = self.lines(img) if merge else [(q, 1) for q in self.boxes(img)]
        check()
        if not found:
            return []
        if self.upside_down(img, [q for q, _ in found]):
            found = [(turned(q), n) for q, n in found]
        read = []
        for q, n in found:
            check()
            chars, crop = self.read(img, q)
            if mean_conf(chars) < 0.75:
                alt, crop2 = self.read(img, turned(q))
                if mean_conf(alt) > mean_conf(chars) + 0.12:
                    q, chars, crop = turned(q), alt, crop2
            if mean_conf(chars) >= self.min_conf and any(c[0].isalnum() for c in chars):
                read.append((q, chars, crop, n))
        everything = " ".join("".join(c[0] for c in r[1]) for r in read)
        arabic = arabic_votes(everything) <= -2
        out = []
        for q, chars, crop, n in read:
            ws = split_words(chars, crop, q, arabic)
            if ws:
                out.append(Line(q, ws, mean_conf(chars), n))
        return out


def mean_conf(chars):
    v = [c[1] for c in chars if c[0] != " "]
    return sum(v) / len(v) if v else 0.0


def empty_middle(col, a, b, default):
    """Middle and width of the widest empty stretch of columns between a and b."""
    if col is None:
        return default, 0
    a, b = max(0, a), min(len(col), b)
    best, start = (0, default), None
    for x in range(a, b + 1):
        if x < b and not col[x]:
            start = x if start is None else start
        elif start is not None:
            best = max(best, (x - start, (x + start) // 2))
            start = None
    return best[1], best[0]


def split_words(chars, crop, quad, arabic):
    """Words with boxes estimated from the character positions and the gaps in the ink."""
    groups = [[]]
    for c in chars:
        if c[0] == " ":
            groups.append([])
        else:
            groups[-1].append(c)
    words = []
    for g in groups:
        t = clean("".join(c[0] for c in g), arabic)
        if not t:
            continue
        if words and all(c in "،؛؟.,!:?" for c in t):
            words[-1] = (words[-1][0] + t, words[-1][1] + g)
        else:
            words.append((t, g))
    if not words:
        return []
    w, h = crop.shape[1], crop.shape[0]
    ink = ink_mask(crop)
    col = ink.any(0) if ink is not None else None
    span = [(min(c[2] for c in g) * w, max(c[2] for c in g) * w) for _, g in words]
    order = sorted(range(len(words)), key=lambda i: sum(span[i]))
    edges = [0] + [empty_middle(col, int(min(span[i][1], span[j][0])), int(max(span[i][1], span[j][0])) + 1,
                                int((span[i][1] + span[j][0]) / 2))[0] for i, j in zip(order, order[1:])] + [w]
    m = 0.15 / 1.3 * h  # the crop has a margin of 0.15 line heights
    out = [None] * len(words)
    for k, i in enumerate(order):
        a, b = edges[k], max(edges[k] + 1, edges[k + 1])
        if col is not None and col[a:b].any():
            on = np.flatnonzero(col[a:b])
            a, b = a + on[0], a + on[-1] + 1
        f = lambda x: min(1.0, max(0.0, (x - m) / max(1, w - 2 * m)))
        out[i] = Word(words[i][0], round(mean_conf(words[i][1]), 4), part(quad, f(a), max(f(b), f(a) + 1e-3)))
    return out


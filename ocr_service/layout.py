"""Join pieces of a line, group lines into blocks, and put everything in reading order."""
import math

import numpy as np

from .geometry import angle, angle_diff, size


def frame(q, a):
    """Axis-aligned x0, y0, x1, y1 of q in coordinates turned by the angle a."""
    t = math.radians(a)
    p = q @ np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return np.array([*p.min(0), *p.max(0)])


def overlap(a0, a1, b0, b1):
    """Shared length as a fraction of the shorter interval."""
    return (min(a1, b1) - max(a0, b0)) / max(1e-6, min(a1 - a0, b1 - b0))


def groups(n, linked):
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i in range(n):
        for j in range(i):
            if find(i) != find(j) and linked(i, j):
                root[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def main_angle(quads):
    """Angle shared by most of the text, weighted by length. None without text."""
    if not len(quads):
        return None
    a, w = [angle(q) for q in quads], np.array([size(q)[0] * min(3, size(q)[0] / size(q)[1]) for q in quads])
    votes = [sum(w[j] for j in range(len(a)) if abs(angle_diff(a[j], x)) < 4) for x in a]
    c = a[int(np.argmax(votes))]
    near = sorted((angle_diff(x, c), k) for x, k in zip(a, w) if abs(angle_diff(x, c)) < 4)
    half, run = sum(k for _, k in near) / 2, 0.0
    for d, k in near:
        run += k
        if run >= half:
            return float(angle_diff(c + d, 0))


def merge_fragments(quads, max_gap=0.9):
    """Join boxes that are pieces of one line. Returns [(quad, number of pieces)]."""
    n = len(quads)
    if n < 2:
        return [(q, 1) for q in quads]
    a = [angle(q) for q in quads]
    wh = [size(q) for q in quads]

    def linked(i, j):
        big, small = (i, j) if wh[i][0] >= wh[j][0] else (j, i)
        d = abs(angle_diff(a[i], a[j]))
        if d > 4 and wh[small][0] > 2 * wh[small][1] or min(d, 180 - d) > 20:
            return False
        hi, hj = wh[i][1], wh[j][1]
        if max(hi, hj) > 1.9 * min(hi, hj):
            return False
        f, g = frame(quads[big], a[big]), frame(quads[small], a[big])
        gap = max(f[0], g[0]) - min(f[2], g[2])
        mid = abs((f[1] + f[3]) - (g[1] + g[3])) / 2
        return overlap(f[1], f[3], g[1], g[3]) > 0.6 and mid < 0.35 * max(hi, hj) and -0.6 * min(hi, hj) < gap < max_gap * min(hi, hj)

    out = []
    for g in groups(n, linked):
        if len(g) == 1:
            out.append((quads[g[0]], 1))
            continue
        t = math.radians(a[max(g, key=lambda i: wh[i][0])])
        b = np.array([frame(quads[i], math.degrees(t)) for i in g])
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        back = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        out.append((np.float32(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ back), len(g)))
    return out


def rows(idx, box):
    """Indices grouped into rows, top to bottom."""
    out = []
    for i in sorted(idx, key=lambda i: box[i][1] + box[i][3]):
        if out and np.median([overlap(box[i][1], box[i][3], box[j][1], box[j][3]) for j in out[-1]]) > 0.5:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def cut(idx, box, rtl):
    """Recursive XY-cut: always split at the widest empty band first."""
    if len(idx) < 2:
        return list(idx)
    best = (0, None, None)
    for ax in (0, 1):
        o = sorted(idx, key=lambda i: box[i][ax])
        end = box[o[0]][ax + 2]
        for k in range(1, len(o)):
            gap = box[o[k]][ax] - end
            if gap > best[0]:
                best = (gap, ax, (o[:k], o[k:]))
            end = max(end, box[o[k]][ax + 2])
    if best[1] is None:
        return [i for r in rows(idx, box) for i in sorted(r, key=lambda i: box[i][0], reverse=rtl)]
    first, second = best[2]
    if best[1] == 0 and rtl:
        first, second = second, first
    return cut(first, box, rtl) + cut(second, box, rtl)


def blocks(quads, rtl):
    """Paragraph-like groups in reading order, each a list of line indices in reading order.
    rtl holds one bool per line."""
    n = len(quads)
    if not n:
        return []
    a = [angle(q) for q in quads]
    h = [size(q)[1] for q in quads]
    page = main_angle(quads)

    def linked(i, j):
        if abs(angle_diff(a[i], a[j])) > 5 or max(h[i], h[j]) > 1.9 * min(h[i], h[j]):
            return False
        t = a[i] if size(quads[i])[0] > size(quads[j])[0] else a[j]
        f, g = frame(quads[i], t), frame(quads[j], t)
        lo, hi = min(h[i], h[j]), max(h[i], h[j])
        gap = max(f[1], g[1]) - min(f[3], g[3])
        # A line without tall or hanging letters looks lower than it is; aligned edges make up for that.
        aligned = min(abs(f[0] - g[0]), abs(f[2] - g[2]), abs(f[0] + f[2] - g[0] - g[2]) / 2) < 0.2 * hi
        limit = 1.05 * (lo + hi) / 2 if aligned and hi < 1.4 * lo else 0.85 * lo
        if gap > limit or gap < -0.6 * lo:
            return False
        return overlap(f[0], f[2], g[0], g[2]) > 0.5

    gs = groups(n, linked)
    page_rtl = sum(size(quads[i])[0] for i in range(n) if rtl[i]) * 2 > sum(size(q)[0] for q in quads)
    out = []
    for g in gs:
        t = main_angle([quads[i] for i in g])
        box = {i: frame(quads[i], t) for i in g}
        # Lines photographed at an angle fan out, so compare their heights at one common position.
        middle = np.mean([(b[0] + b[2]) / 2 for b in box.values()])
        for i in g:
            b, slope = box[i], math.tan(math.radians(angle_diff(a[i], t)))
            y, half = (b[1] + b[3]) / 2 + slope * (middle - (b[0] + b[2]) / 2), h[i] / 2
            box[i] = np.array([b[0], y - half, b[2], y + half])
        g_rtl = sum(size(quads[i])[0] for i in g if rtl[i]) * 2 > sum(size(quads[i])[0] for i in g)
        out.append([i for r in rows(g, box) for i in sorted(r, key=lambda i: box[i][0], reverse=g_rtl)])
    box = {}
    for k, g in enumerate(out):
        b = np.array([frame(quads[i], page) for i in g])
        box[k] = np.array([*b[:, :2].min(0), *b[:, 2:].max(0)])
    return [out[k] for k in cut(range(len(out)), box, page_rtl)]


def hull_quad(quads):
    """One box around several lines, at their common angle."""
    t = math.radians(main_angle(quads))
    b = np.array([frame(q, math.degrees(t)) for q in quads])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ np.array(
        [[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])

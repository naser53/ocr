"""Quads are 4x2 float32 arrays: TL, TR, BR, BL as seen with the text upright. Image y points down."""
import math

import cv2
import numpy as np


def angle(q):
    return math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


def size(q):
    return float(np.linalg.norm(q[0] - q[1]) + np.linalg.norm(q[3] - q[2])) / 2, \
        float(np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2


def order_quad(p):
    """Order corners with the text along the long side and the angle in (-90, 90]."""
    p = np.asarray(p, np.float32)
    if cv2.contourArea(p, oriented=True) < 0:
        p = p[::-1]
    if np.linalg.norm(p[0] - p[1]) < np.linalg.norm(p[1] - p[2]):
        p = np.roll(p, -1, 0)
    return p if -90 < angle(p) <= 90 else np.roll(p, 2, 0)


def turned(q):
    """The same box read upside down."""
    return np.roll(q, 2, 0)


def pad(q, dx, dy=None):
    """Move the sides outwards: dx along the text, dy across it."""
    dy = dx if dy is None else dy
    u = (q[1] - q[0]) / max(1e-6, float(np.linalg.norm(q[1] - q[0])))
    v = (q[3] - q[0]) / max(1e-6, float(np.linalg.norm(q[3] - q[0])))
    return (q + np.stack([-u * dx - v * dy, u * dx - v * dy, u * dx + v * dy, v * dy - u * dx])).astype(np.float32)


def part(q, a, b):
    """The slice of q between the fractions a and b of its width."""
    top, bottom = q[1] - q[0], q[2] - q[3]
    return np.stack([q[0] + top * a, q[0] + top * b, q[3] + bottom * b, q[3] + bottom * a]).astype(np.float32)


def rectify(img, q, height=None):
    """Upright crop of q, and the matrix from image points to crop points."""
    w, h = size(q)
    k = (height or h) / max(h, 1)
    w, h = max(1, round(w * k)), max(1, round(h * k))
    m = cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    flags = cv2.INTER_CUBIC if k > 0.7 else cv2.INTER_AREA
    if k < 0.5:  # warping cannot average pixels, so shrink the image region first
        x0, y0 = np.floor(q.min(0)).astype(int).clip(0) - 0
        x1, y1 = np.ceil(q.max(0)).astype(int) + 1
        sub = img[y0:y1, x0:x1]
        if sub.size:
            f = k * 1.4
            small = cv2.resize(sub, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            to_small = np.array([[small.shape[1] / sub.shape[1], 0, 0], [0, small.shape[0] / sub.shape[0], 0], [0, 0, 1]]) \
                @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
            crop = cv2.warpPerspective(small, m @ np.linalg.inv(to_small), (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
            return crop, m
    return cv2.warpPerspective(img, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE), m


def ink_mask(crop):
    """Binary mask of the text in an upright crop, or None when there is no clear contrast."""
    g = cv2.GaussianBlur(crop, (3, 3), 0).astype(np.int16)
    d = np.abs(g - np.median(g.reshape(-1, 3), axis=0)).max(2).clip(0, 255).astype(np.uint8)
    t, ink = cv2.threshold(d, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if t < 12 or not 0.01 < ink.mean() < 0.6:
        return None
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ink[(st[:, cv2.CC_STAT_AREA] < 14)[lab]] = 0
    return ink


def tight_box(ink, a=0.0):
    ys, xs = np.nonzero(ink)
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    u, v = xs * c + ys * s, ys * c - xs * s
    x0, x1, y0, y1 = u.min(), u.max() + 1, v.min(), v.max() + 1
    return np.float32([[x * c - y * s, x * s + y * c] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])


def refine(img, q):
    """Fit q to the ink: exact angle from the row profile, then the tight box."""
    crop, m = rectify(img, q, 96)
    ink = ink_mask(crop)
    if ink is None:
        return q
    ys, xs = np.nonzero(ink)
    if len(xs) < 50:
        return q
    cx = crop.shape[1] / 2

    def sharp(a):
        y = ys - math.tan(math.radians(a)) * (xs - cx)
        hist = np.bincount((y + 60).clip(0, 250).round().astype(int), minlength=252).astype(float)
        return (np.diff(np.convolve(hist, [0.25, 0.5, 0.25])) ** 2).sum()

    a = 0.0
    if crop.shape[1] > 2 * crop.shape[0]:  # shorter text cannot show its angle
        a = max(np.arange(-3, 3.01, 0.25), key=sharp)
        a = max(np.arange(a - 0.25, a + 0.26, 0.05), key=sharp)
    return cv2.perspectiveTransform(tight_box(ink, a)[None], np.linalg.inv(m))[0]


def set_angle(img, q, a):
    """Turn a short box to the angle of its neighbours and fit it to the ink again."""
    c, (w, h) = q.mean(0), size(q)
    t = math.radians(a)
    u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    box = np.float32([c + sx * u * w / 2 + sy * v * h / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    box = pad(box, 0.12 * h)
    crop, m = rectify(img, box, 96)
    ink = ink_mask(crop)
    if ink is None or not ink.any():
        return box
    return cv2.perspectiveTransform(tight_box(ink)[None], np.linalg.inv(m))[0]

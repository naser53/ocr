"""Box and angle accuracy on lines whose true corners are known.
Usage: geometry.py MODEL_DIR FONT_DIR [DEBUG_DIR]"""
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ppocr import PPOCR, angle
from run import dist, norm

MODELS, FONTS = sys.argv[1:3]
DEBUG = sys.argv[3] if len(sys.argv) > 3 else None
LINES = ["جلسه فردا برگزار می‌شود", "باران شدیدی در راه است", "Fresh bread every morning", "مسیر خروج از سمت راست"]
ANGLES = [0, 2, -3, 7, -12, 20, -30, 40, 45, -45, 55, -65, 80, 90, -90, 110, -135, 160, 180]


def sample(angle, size, persp=False):
    """Image plus the true ink corners (TL, TR, BR, BL as seen on upright text)."""
    n = 1100
    f = ImageFont.truetype(f"{FONTS}/Vazirmatn.ttf", size)
    im = Image.new("RGB", (n, n), (245, 243, 238))
    d = ImageDraw.Draw(im)
    quads = []
    for i, t in enumerate(LINES):
        kw = dict(font=f, anchor="mm", direction="rtl" if t[0] > "z" else "ltr")
        at = (n / 2, n / 2 + (i - 1.5) * size * 2.6)
        d.text(at, t, fill=(30, 30, 40), **kw)
        one = Image.new("L", (n, n), 0)
        ImageDraw.Draw(one).text(at, t, fill=255, **kw)
        x0, y0, x1, y1 = one.point(lambda v: 255 * (v > 100)).getbbox()
        quads.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    m = np.vstack([cv2.getRotationMatrix2D((n / 2, n / 2), -angle, 1), [0, 0, 1]])
    if persp:
        src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
        m = cv2.getPerspectiveTransform(src, np.float32([[60, 40], [n - 30, 0], [n - 110, n - 20], [20, n - 90]])) @ m
    img = cv2.warpPerspective(np.asarray(im)[:, :, ::-1], m, (n, n), flags=cv2.INTER_CUBIC, borderValue=(238, 243, 245))
    img = np.clip(img + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img, [cv2.perspectiveTransform(np.float32([q]), m)[0] for q in quads]


def iou(a, b):
    inter = cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0]
    return inter / (cv2.contourArea(np.float32(a)) + cv2.contourArea(np.float32(b)) - inter)


def main():
    ocr = PPOCR(f"{MODELS}/pp-ocrv5_mobile_det.onnx", f"{MODELS}/arabic_pp-ocrv5_mobile_rec.onnx",
                f"{MODELS}/arabic_dict.txt")
    print("| case | found | corner order ok | angle err max | corner err mean/max (% of height) | IoU min | CER | s |")
    print("|---|---|---|---|---|---|---|---|")
    tot = []
    for size in (44, 22):
        for case in ANGLES + (["perspective"] if size == 44 else []):
            persp = case == "perspective"
            img, truth = sample(12 if persp else case, size, persp)
            t = time.perf_counter()
            res = ocr(img)
            dt = time.perf_counter() - t
            ang, cor, ious, cers, ordered, found = [], [], [], [], 0, 0
            for q, text in zip(truth, LINES):
                best = max(res, key=lambda r: iou(r[0], q), default=None)
                if best is None or iou(best[0], q) < 0.3:
                    cers.append(1.0)
                    continue
                found += 1
                e = (angle(best[0]) - angle(q) + 180) % 360 - 180
                h = np.linalg.norm(q[0] - q[3])
                c = np.linalg.norm(np.float32(best[0]) - q, axis=1) / h
                ordered += abs(e) < 45
                ang.append(abs(e)), cor.append(c), ious.append(iou(best[0], q))
                cers.append(dist(norm(text), norm(best[1])) / len(norm(text)))
            extra = f" +{len(res) - found} extra" if len(res) > found else ""
            print(f"| {size}px {case} | {found}/{len(truth)}{extra} | {ordered}/{len(truth)} | {max(ang, default=0):.2f}° | "
                  f"{np.mean(cor):.0%} / {np.max(cor):.0%} | {min(ious, default=0):.2f} | {np.mean(cers):.0%} | {dt:.2f} |")
            tot.append((np.mean(ang), np.mean(cor), np.mean(ious), np.mean(cers), ordered / len(truth)))
            if DEBUG:
                for q in truth:
                    cv2.polylines(img, [np.int32(q)], True, (0, 170, 0), 1)
                for q, *_ in res:
                    cv2.polylines(img, [np.int32(q)], True, (0, 0, 255), 2)
                    cv2.circle(img, tuple(int(v) for v in q[0]), 7, (255, 0, 0), -1)
                cv2.imwrite(f"{DEBUG}/{size}_{case}.png", img)
    a, c, i, e, o = np.mean(tot, axis=0)
    print(f"MEAN angle err {a:.2f}°, corner err {c:.0%}, IoU {i:.2f}, CER {e:.1%}, order ok {o:.0%}")


if __name__ == "__main__":
    main()

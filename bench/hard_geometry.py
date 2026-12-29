"""Lines at different angles in one image, on plain and busy backgrounds.
Usage: hard_geometry.py MODEL_DIR FONT_DIR OUT_DIR"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import iou
from ppocr import PPOCR, angle
from run import dist, norm

MODELS, FONTS, OUT = sys.argv[1:4]
ITEMS = [("جلسه فردا برگزار می‌شود", 330, 200, 25), ("باران شدیدی در راه است", 950, 220, -18),
         ("Fresh bread every morning", 330, 620, 90), ("مسیر خروج از سمت راست", 780, 560, 4),
         ("ورود افراد متفرقه ممنوع است", 850, 950, -40), ("غذای امروز", 180, 1050, 12)]
N = 1200


def background(kind):
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    rng = np.random.default_rng(3)
    if kind == "plain":
        return np.full((N, N, 3), 240, np.float32)
    if kind == "gradient":
        return np.dstack([150 + x / 14, 170 + y / 16, 215 - x / 20])
    b = cv2.resize(rng.uniform(120, 250, (40, 40, 3)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    return b + rng.normal(0, 10, b.shape)


def main():
    ocr = PPOCR(f"{MODELS}/pp-ocrv5_mobile_det.onnx", f"{MODELS}/arabic_pp-ocrv5_mobile_rec.onnx", f"{MODELS}/arabic_dict.txt")
    font = ImageFont.truetype(f"{FONTS}/Vazirmatn.ttf", 40)
    for kind in ("plain", "gradient", "busy"):
        img, truth = background(kind), []
        for text, cx, cy, a in ITEMS:
            lay = Image.new("L", (N, N), 0)
            ImageDraw.Draw(lay).text((cx, cy), text, fill=255, font=font, anchor="mm",
                                     direction="rtl" if text[0] > "z" else "ltr")
            x0, y0, x1, y1 = lay.point(lambda v: 255 * (v > 100)).getbbox()
            m = cv2.getRotationMatrix2D((cx, cy), -a, 1)
            al = cv2.warpAffine(np.asarray(lay), m, (N, N), flags=cv2.INTER_CUBIC)[..., None] / 255
            img = img * (1 - al) + np.array([40, 25, 20]) * al
            truth.append(cv2.transform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), m)[0])
        img = img.clip(0, 255).astype(np.uint8)
        res = ocr(img)
        print(kind, "- boxes:", len(res), "of", len(ITEMS))
        for (text, *_, a), q in zip(ITEMS, truth):
            b = max(res, key=lambda r: iou(r[0], q))
            e = abs((angle(b[0]) - a + 180) % 360 - 180)
            c = np.linalg.norm(b[0] - q, axis=1).max() / np.linalg.norm(q[0] - q[3])
            print(f"  {a:>4}°: angle err {e:.2f}°, worst corner {c:.0%} of height, IoU {iou(b[0], q):.2f}, "
                  f"CER {dist(norm(text), norm(b[1])) / len(norm(text)):.0%}")
        for q, *_ in res:
            cv2.polylines(img, [np.int32(q)], True, (0, 0, 255), 2)
            cv2.circle(img, tuple(int(v) for v in q[0]), 7, (255, 0, 0), -1)
        cv2.imwrite(f"{OUT}/hard_{kind}.png", img)


main()

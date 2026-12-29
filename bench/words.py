"""Word box accuracy: every word is drawn on its own, so its true box is known.
Usage: python -m bench.words MODEL_DIR FONT_DIR"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_service.engines.ppocr import PPOCR

from .run import norm

LINES = ["جلسه فردا ساعت ۱۰:۳۰ برگزار شد", "مبلغ قابل پرداخت ۹۴۷ تومان است", "برنامه Telegram را نصب کنید",
         "Fresh bread every morning at 7", "باران شدیدی در راه است", "تلفن تماس ۰۲۱۸۸۷۶۵۴۳۲ داخلی ۱۲"]


def main():
    models, fonts = sys.argv[1:3]
    ocr = PPOCR(models)
    n = 1300
    for name in ("Vazirmatn", "Naskh"):
        f = ImageFont.truetype(f"{fonts}/{name}.ttf", 40)
        for a in (0, 8, -25, 90, 160):
            im = Image.new("L", (n, n), 0)
            truth = []
            for i, t in enumerate(LINES):
                rtl = t[0] > "z"
                y, x = 330 + i * 110, 1000 if rtl else 300
                for w in t.split():
                    one = Image.new("L", (n, n), 0)
                    d = "rtl" if any("آ" <= c <= "ی" for c in w) else "ltr"
                    ImageDraw.Draw(one).text((x, y), w, font=f, fill=255, anchor="rs" if rtl else "ls", direction=d)
                    im.paste(255, mask=one)
                    x0, y0, x1, y1 = one.point(lambda v: 255 * (v > 100)).getbbox()
                    truth.append((w, x0, x1))
                    x += (-1 if rtl else 1) * (f.getlength(w, direction=d) + 12)
                truth[-len(t.split()):] = [(w, np.float32([[x0, y - 50], [x1, y - 50], [x1, y + 25], [x0, y + 25]]))
                                           for w, x0, x1 in truth[-len(t.split()):]]
            m = cv2.getRotationMatrix2D((n / 2, n / 2), -a, 1)
            al = cv2.warpAffine(np.asarray(im), m, (n, n), flags=cv2.INTER_CUBIC)
            img = np.repeat((245 - 0.85 * al)[..., None], 3, 2).astype(np.uint8)
            res = ocr(img)
            right, scores = 0, []
            back = cv2.invertAffineTransform(m)
            words = [(w.text, cv2.transform(np.float32([w.quad]), back)[0]) for r in res for w in r.words]
            for t, q in truth:
                cand = [(t2, b) for t2, b in words if b[:, 1].mean() > q[0][1] and b[:, 1].mean() < q[2][1]]
                x = lambda b: (b[:, 0].min(), b[:, 0].max())
                def share(b):
                    (a0, a1), (b0, b1) = x(b), x(q)
                    return max(0, min(a1, b1) - max(a0, b0)) / (max(a1, b1) - min(a0, b0))
                if cand:
                    t2, b = max(cand, key=lambda c: share(c[1]))
                    scores.append(share(b))
                    right += norm(t2) == norm(t)
                else:
                    scores.append(0)
            print(f"{name} {a:>4}°: {len(truth)} words, right text {right}, along-line overlap mean {np.mean(scores):.2f}, "
                  f"under 0.8: {sum(s < 0.8 for s in scores)}")


main()

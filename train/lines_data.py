"""Synthetic text lines for the script/digit model.

Every line is assembled left to right from pieces (Persian text, Latin text, Persian number), so the
script of each column and the visual order of the digits are known exactly.
"""
import glob
import random

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

H, MAXW, STRIDE = 40, 560, 4
GAP, FA, LATIN, DIGIT = range(4)
SEPS = "/:.,-%"  # classes 11..16; 0 is the CTC blank, 1..10 are the digits
WORDS = """از به در با که را این آن است برای یک خود تا بر هم نیز باید شد شده می کرد کند های هر ما من شما او آنها امروز فردا
دیروز ساعت تاریخ قیمت مبلغ تومان ریال هزار میلیون شماره تلفن تماس آدرس خیابان کوچه پلاک طبقه واحد کد پستی فاکتور خرید فروش
تخفیف درصد سال ماه روز هفته صبح عصر شب کتاب مدرسه دانشگاه گزارش خبر ایران تهران پژوهش گفتگو ژاله چای لطفا ورود خروج ممنوع
نسخه برنامه فایل ایمیل رمز کاربر حساب پرداخت سفارش ارسال رایگان محصول جدید ویژه پایان شروع جلسه گروه صفحه بخش فصل ماده تبصره
مجموع مانده بدهی کیلو متر گرم لیتر عدد نفر بار دقیقه ثانیه پرونده قرارداد شناسه ملی نام خانوادگی تولد اعتبار انقضا""".split()
LETTERS = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآئ"
LATIN_WORDS = """the of and to in is you that it he was for on are with as his they at be this have from or one had by word but not what all
were we when your can said there use an each which she do how their if will up other about out many then them these so some her would
make like him into time has look two more write go see number no way could people my than first water been call who its now find long
Android Google Windows iPhone Telegram Email PDF USB WiFi Excel Word Office Linux Python Samsung Apple Intel HTML SMS GPS CPU VIP""".split()
FA_DIGITS, AR_DIGITS = "۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩"


class Fonts:
    def __init__(self, folder):
        self.ar, self.la = [], []
        for p in sorted(glob.glob(folder + "/*.ttf")):
            cmap = TTFont(p, lazy=True).getBestCmap()
            fa = all(ord(c) in cmap for c in LETTERS + FA_DIGITS)
            if fa:
                self.ar.append(p)
            if all(ord(c) in cmap for c in "abcxyzABCXYZ0123456789"):
                self.la.append(p)
        self.cache = {}

    def get(self, path, size, rng):
        wght = rng.choice([300, 400, 400, 500, 700, 800])
        key = path, size, wght
        if key not in self.cache:
            f = ImageFont.truetype(path, size)
            try:
                axes = f.get_variation_axes()
                f.set_variation_by_axes([
                    min(max(wght, a["minimum"]), a["maximum"]) if b"eight" in a["name"] else a["default"] for a in axes])
            except OSError:
                pass
            self.cache[key] = f
        return self.cache[key]


def number(rng):
    d = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    k = rng.random()
    if k < 0.45:
        return d(rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 10, 11]))
    if k < 0.6:
        return f"{d(rng.choice([2, 4]))}/{d(2)}/{d(2)}"
    if k < 0.68:
        return f"{d(rng.choice([1, 2]))}:{d(2)}"
    if k < 0.76:
        return f"{d(rng.choice([1, 2, 4]))}{rng.choice('/.')}{d(rng.choice([1, 2, 3]))}"
    if k < 0.88:
        return ",".join([d(rng.choice([1, 2, 3]))] + [d(3) for _ in range(rng.choice([1, 1, 2]))])
    if k < 0.94:
        return f"{d(3)}-{d(rng.choice([4, 7, 8]))}"
    return d(rng.choice([1, 2])) + "%"


def persian(rng):
    out = []
    for _ in range(rng.choice([1, 1, 2, 3])):
        if rng.random() < 0.6:
            w = rng.choice(WORDS)
        else:
            w = "".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 7)))
        out.append(w + rng.choice(["", "", "", "", "", ":", "،", ".", "؟", ")"]))
    return " ".join(out)


def latin(rng):
    out = []
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        k = rng.random()
        if k < 0.55:
            w = rng.choice(LATIN_WORDS)
            w = rng.choice([w, w, w.upper(), w.capitalize()])
        elif k < 0.75:
            w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(1, 8)))
        else:
            w = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 8)))
            if rng.random() < 0.3:
                w = w[:2] + rng.choice("./:-,") + w[2:] + "0"
        out.append(w + rng.choice(["", "", "", "", ",", ".", "!", "?"]))
    return " ".join(out)


def make(fonts, rng):
    """One line: uint8 image (H, w), column classes per frame, digit labels in visual order."""
    size = rng.randint(30, 60)
    ar = fonts.get(rng.choice(fonts.ar), size, rng)
    la = fonts.get(rng.choice(fonts.la), int(size * rng.uniform(0.8, 1.05)), rng)
    kinds = rng.choices(
        [[FA], [LATIN], [DIGIT], [FA, DIGIT], [DIGIT, FA], [FA, DIGIT, FA], [FA, LATIN, FA], [LATIN, FA], [FA, LATIN],
         [FA, DIGIT, FA, DIGIT], [DIGIT, FA, DIGIT], [LATIN, DIGIT], [FA, DIGIT, FA, LATIN, FA]],
        [6, 7, 8, 14, 14, 18, 10, 5, 5, 8, 6, 2, 4])[0]
    ink = Image.new("L", (size * 60, size * 4), 0)
    d = ImageDraw.Draw(ink)
    x, base, spans, labels = size, int(size * 2.2), [], []
    glyphs = FA_DIGITS if rng.random() < 0.85 else AR_DIGITS
    for k in kinds:
        if k == FA:
            t, f, kw = persian(rng), ar, dict(direction="rtl")
        elif k == LATIN:
            t, f, kw = latin(rng), la, dict(direction="ltr")
        else:
            n, f, kw = number(rng), ar, dict(direction="ltr")
            labels += [int(c) + 1 if c.isdigit() else 11 + SEPS.index(c) for c in n]
            t = "".join(glyphs[int(c)] if c.isdigit() else c for c in n)
        x0, _, x1, _ = d.textbbox((x, base), t, font=f, anchor="ls", **kw)
        d.text((x, base), t, font=f, fill=255, anchor="ls", **kw)
        spans.append((k, x0, x1))
        x = int(max(x1, x + d.textlength(t, font=f, **kw)) + size * rng.uniform(0.12, 0.6))
        if x > size * 55:
            return None
    a = np.asarray(ink)
    if rng.random() < 0.5:
        a = cv2.warpAffine(a, cv2.getRotationMatrix2D((x / 2, base), rng.uniform(-0.8, 0.8), 1), a.shape[::-1])
    ys, xs = np.nonzero(a > 60)
    if len(xs) < 20:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = (y1 - y0) * np.array([rng.uniform(0, 0.3) for _ in range(4)])
    y0, y1, x0, x1 = int(max(0, y0 - m[0])), int(y1 + m[1]), int(max(0, x0 - m[2])), int(x1 + m[3])
    a = a[y0:y1, x0:x1]
    sx = H / a.shape[0] * rng.uniform(0.8, 1.3)
    w = int(a.shape[1] * sx)
    if not 16 <= w <= MAXW:
        return None
    if rng.random() < 0.3:  # low resolution source
        r = rng.uniform(14, 28) / a.shape[0]
        a = cv2.resize(a, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    al = cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    frames = np.zeros((w + STRIDE - 1) // STRIDE, np.int8)
    for k, s0, s1 in spans:
        s0, s1 = (s0 - x0) * sx, (s1 - x0) * sx
        c = np.arange(len(frames)) * STRIDE + STRIDE / 2
        frames[(c >= s0) & (c <= s1)] = k
    # Colours, uneven light, ruled lines, blur, noise.
    lo, hi = rng.uniform(0, 110), rng.uniform(150, 255)
    fg, bg = (lo, hi) if rng.random() < 0.75 else (hi, lo)
    back = np.full((H, w), bg, np.float32)
    if rng.random() < 0.3:
        back += np.linspace(-1, 1, w)[None] * rng.uniform(-25, 25) + np.linspace(-1, 1, H)[:, None] * rng.uniform(-20, 20)
    if rng.random() < 0.12:
        back[rng.randrange(H // 2, H)] += rng.uniform(-60, 60)
    img = back * (1 - al) + fg * al
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.6:
        img += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(1, 14), img.shape)
    img = img.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [1, rng.randint(30, 90)])[1], 0)
    return img, frames, labels


def _chunk(args):
    folder, seed, n = args
    cv2.setNumThreads(1)
    rng, fonts, out = random.Random(seed), Fonts(folder), []
    while len(out) < n:
        s = make(fonts, rng)
        if s and len(s[2]) <= 40:
            out.append(s)
    return out


def dataset(folder, n, seed, procs=4):
    from multiprocessing import get_context
    size = 500
    with get_context("spawn").Pool(procs) as p:
        parts = p.map(_chunk, [(folder, seed * 100000 + i, size) for i in range(n // size)], chunksize=1)
    return [s for part in parts for s in part]

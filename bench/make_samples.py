"""Synthetic Persian test images with known text. Usage: python -m bench.make_samples FONT_DIR OUT_DIR [holdout]"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS, OUT = sys.argv[1:3]
HOLDOUT = "holdout" in sys.argv[3:]
os.makedirs(OUT, exist_ok=True)
random.seed(1)
np.random.seed(1)
LINES = [
    "امروز هوا خیلی خوب است", "لطفاً پیش از ورود زنگ بزنید", "قیمت هر کیلو ۲۵۰ هزار تومان",
    "کتاب را روی میز گذاشتم و رفتم", "ساعت کار از ۸ صبح تا ۵ عصر", "پژوهشگران گزارش تازه‌ای منتشر کردند",
    "چرا دیروز به مدرسه نیامدی؟", "شماره پرونده: ۱۴۰۵/۳۲۷", "گفتگو با همسایه‌ها ادامه دارد",
    "فروش ویژه فقط تا پایان هفته", "آدرس جدید فروشگاه را یادداشت کنید", "دوستت دارم مادر عزیزم",
]
EN = ["Special offer this week only", "Order number 48213", "Please call before 5 PM", "Welcome to our new store"]

MIXED = ["نسخه جدید Android منتشر شد", "ایمیل خود را در Gmail باز کنید", "فایل PDF را دانلود کنید"]
if HOLDOUT:  # sentences never used while tuning
    LINES = [
        "جلسه فردا ساعت ۱۰:۳۰ برگزار می‌شود", "تلفن تماس ۰۲۱۸۸۷۶۵۴۳۲", "باران شدیدی در راه است",
        "ژاکت قرمز را از کمد بردار", "مبلغ قابل پرداخت ۹۴۷ تومان", "ورود افراد متفرقه ممنوع است",
        "تاریخ انقضا ۱۴۰۶/۰۲/۱۹", "غذای امروز قورمه‌سبزی است", "چند نفر در صف ایستاده بودند؟",
        "مسیر خروج از سمت راست", "عکس‌های سفر را برایم بفرست", "حساب شما با موفقیت شارژ شد",
    ]
    EN = ["The meeting starts at 10:30", "Invoice total 947 dollars", "Do not enter this room", "Fresh bread every morning"]
    MIXED = ["برنامه Telegram را نصب کنید", "رمز WiFi را وارد کنید", "کابل USB همراه دستگاه است"]


def page(name, font, lines, size=40, wght=400, fg=(25, 25, 25), bg=(255, 255, 255), angle=0, noise=0, blur=0, lead=1.9):
    f = ImageFont.truetype(f"{FONTS}/{font}.ttf", size)
    try:
        f.set_variation_by_axes([wght])
    except OSError:
        pass
    step = int(size * lead)
    im = Image.new("RGB", (1000, step * len(lines) + 120), bg)
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        rtl = any("\u0600" <= c <= "\u06ff" for c in t)
        d.text((940 if rtl else 60, 60 + i * step), t, fill=fg, font=f, anchor="ra" if rtl else "la",
               direction="rtl" if rtl else "ltr")
    if angle:
        im = im.rotate(-angle, expand=True, fillcolor=bg, resample=Image.BICUBIC)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    if noise:
        a = np.asarray(im).astype(float) + np.random.normal(0, noise, (im.height, im.width, 1))
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    im.save(f"{OUT}/{name}.jpg", quality=85)
    return {"name": name, "lines": lines, "angle": angle}


def pick(n=6):
    return random.sample(LINES, n)


m = [
    page("vazir_clean", "Vazirmatn", LINES),
    page("vazir_bold", "Vazirmatn", pick(), wght=800),
    page("vazir_small_16px", "Vazirmatn", LINES, size=16),
    page("naskh_clean", "Naskh", LINES),
    page("lalezar_display", "Lalezar", pick(), size=54),
    page("vazir_dark_bg", "Vazirmatn", pick(), fg=(250, 240, 200), bg=(30, 60, 110)),
    page("vazir_noise_blur", "Vazirmatn", pick(), noise=18, blur=1.2),
    page("vazir_rot5", "Vazirmatn", pick(), angle=5),
    page("vazir_rot15", "Vazirmatn", pick(), angle=15),
    page("vazir_rot30", "Vazirmatn", pick(), angle=30),
    page("nastaliq", "Nastaliq", pick(), lead=2.8),
    page("gulzar_nastaliq", "Gulzar", pick(), lead=2.8),
    page("english", "Vazirmatn", EN),
    page("mixed_fa_en", "Vazirmatn", MIXED),
]
json.dump(m, open(f"{OUT}/truth.json", "w"), ensure_ascii=False, indent=1)

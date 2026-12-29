"""Style accuracy on drawn lines with known style. FONT_DIR has family@CATEGORY@File.ttf files; only the families the
category model never saw are used. Usage: python -m bench.style MODEL_DIR FONT_DIR"""
import glob
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_service.geometry import refine
from ocr_service.style import Style

UNSEEN = {"arimo", "roboto", "lato", "tinos", "lora", "ptserif", "caveat", "kalam", "patrickhand", "homemadeapple"}
TEXT = ["Special offer this week only", "Order number 48213", "Please call before 5 PM", "The meeting starts at 10:30",
        "Welcome", "Invoice total 947 dollars", "a new year on our own", "Total", "Fresh bread every morning"]
CAT = {"SERIF": "serif", "SANS_SERIF": "sans", "HANDWRITING": "handwriting"}


def main():
    models, fonts = sys.argv[1:3]
    st, rng = Style(models), random.Random(int(os.environ.get('SEED', 4)))
    files = [p for p in sorted(glob.glob(fonts + "/*.ttf")) if os.path.basename(p).split("@")[0] in UNSEEN]
    ok, n, errs, conf = defaultdict(int), defaultdict(int), defaultdict(list), defaultdict(list)
    wrong = defaultdict(list)
    for t in range(500):
        p = rng.choice(files)
        fam, cat, name = os.path.basename(p).split("@")
        px, text = rng.choice([14, 18, 24, 32, 48, 72]), rng.choice(TEXT)
        f = ImageFont.truetype(p, px * 3)
        weight = 700 if "Bold" in name else 400
        try:
            axes = f.get_variation_axes()
            weight = rng.choice([400, 700])
            f.set_variation_by_axes([min(max(weight, a["minimum"]), a["maximum"]) if b"eight" in a["name"] else a["default"] for a in axes])
            weight = 400 if not any(b"eight" in a["name"] and a["maximum"] >= 700 for a in axes) else weight
        except OSError:
            pass
        dark, light = [[rng.randint(a, b) for _ in range(3)] for a, b in ((0, 90), (190, 255))]
        fg, bg = (dark, light) if rng.random() < 0.7 else (light, dark)
        w = int(f.getlength(text)) + px * 12
        im = Image.new("RGB", (w, px * 12), tuple(bg))
        d = ImageDraw.Draw(im)
        x0, y0, x1, y1 = d.textbbox((px * 6, px * 7), text, font=f, anchor="ls")
        d.text((px * 6, px * 7), text, font=f, fill=tuple(fg), anchor="ls")
        line = rng.random()
        if line < 0.25:
            d.line((px * 6, px * 7 + px * 0.4, px * 6 + f.getlength(text), px * 7 + px * 0.4), fill=tuple(fg), width=max(1, px // 5))
        elif line < 0.4:
            d.line((0, px * 7 + px * 0.5, w, px * 7 + px * 0.5), fill=tuple(fg), width=max(1, px // 8))
        im = im.resize((w // 3, px * 4), Image.LANCZOS)
        a = np.asarray(im)[:, :, ::-1].astype(float) + np.random.default_rng(t).normal(0, 4, (im.height, im.width, 3))
        img = cv2.imdecode(cv2.imencode(".jpg", a.clip(0, 255).astype(np.uint8), [1, 90])[1], 1)
        q = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) / 3
        s = st(img, refine(img, q), text)
        truth = {"font_category": CAT[cat], "bold": weight >= 600, "italic": "Italic" in name, "underline": line < 0.25}
        if cat == "HANDWRITING":
            truth = {k: truth[k] for k in ("font_category", "underline")}
        for k, v in truth.items():
            n[k] += 1
            if s[k]["status"] == "unknown":
                n[k + " unknown"] += 1
                continue
            good = s[k]["value"] == v
            ok[k] += good
            conf[k, good].append(s[k]["confidence"])
            if not good:
                wrong[k].append((fam, name[:22], px, text[:12], s[k]["value"], s[k]["confidence"]))
        if s["font_size_px"]["value"] and cat != "HANDWRITING":
            errs["font_size_px, % off"].append(abs(s["font_size_px"]["value"] / px - 1) * 100)
        for k, c in (("text_color", fg), ("background_color", bg)):
            if s[k]["value"]:
                got = [int(s[k]["value"][i:i + 2], 16) for i in (1, 3, 5)]
                errs[k + f", levels off ({'14-18' if px < 20 else '24+'} px)"].append(max(abs(a - b) for a, b in zip(got, c)))
    for k in ("font_category", "bold", "italic", "underline"):
        u = n[k + " unknown"]
        print(f"{k}: {ok[k] / max(1, n[k] - u):.1%} right, {u}/{n[k]} unknown, confidence when right "
              f"{np.mean(conf[k, True]):.2f}, when wrong {np.mean(conf[k, False]) if conf[k, False] else 0:.2f}")
        if "-v" in sys.argv:
            print("   ", *wrong[k][:14], sep="\n    ")
    for k, v in sorted(errs.items()):
        print(f"{k}: median {np.median(v):.1f}, 90% under {np.percentile(v, 90):.1f}")


main()

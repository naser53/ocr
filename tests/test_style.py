import os

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ocr_service.geometry import refine
from ocr_service.style import FONT, Style

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")


@pytest.fixture(scope="module")
def style():
    return Style(MODELS)


def draw(text="Special offer this week", px=40, weight=400, fg="#C01020", bg="#F0F0E0", under=None, turn=0, shear=0.0):
    f = ImageFont.truetype(FONT, px)
    f.set_variation_by_axes([weight])
    im = Image.new("RGB", (900, 900), bg)
    d = ImageDraw.Draw(im)
    rtl = text[0] > "z"
    kw = dict(font=f, anchor="ms", direction="rtl" if rtl else "ltr")
    d.text((450, 450), text, fill=fg, **kw)
    x0, y0, x1, y1 = d.textbbox((450, 450), text, **kw)
    if under == "text":
        d.line((x0, 450 + px * 0.42, x1, 450 + px * 0.42), fill=fg, width=3)
    if under == "ruled":
        d.line((0, 450 + px * 0.42, 900, 450 + px * 0.42), fill=fg, width=2)
    if shear:
        im = im.transform(im.size, Image.AFFINE, (1, shear, -shear * 450, 0, 1, 0), Image.BICUBIC, fillcolor=bg)
    q = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    im = im.rotate(-turn, Image.BICUBIC, center=(450, 450), fillcolor=bg)
    t = np.radians(turn)
    q = (q - 450) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + 450
    img = np.asarray(im)[:, :, ::-1].copy()
    return img, refine(img, q.astype(np.float32)), text


def near(a, b, tol):
    rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)])
    return np.abs(rgb(a) - rgb(b)).max() <= tol


@pytest.mark.parametrize("turn", [0, 25, 90, -140])
@pytest.mark.parametrize("weight,bold", [(400, False), (700, True)])
def test_size_weight_colours(style, turn, weight, bold):
    s = style(*draw(weight=weight, turn=turn))
    assert abs(s["font_size_px"]["value"] - 40) < 2.5 and s["bold"]["value"] is bold
    assert s["italic"]["value"] is False and s["underline"]["value"] is False
    assert near(s["text_color"]["value"], "#C01020", 20) and near(s["background_color"]["value"], "#F0F0E0", 4)
    assert s["font_name"] == {"status": "unknown", "value": None, "confidence": 0.0}


def test_size_does_not_depend_on_the_letters(style):
    for t in ("once more now", "HELLO", "jumpy quay", "امروز هوا خوب است"):
        assert abs(style(*draw(t))["font_size_px"]["value"] - 40) < 3, t


def test_underline_but_not_ruled_paper(style):
    a, b = style(*draw(under="text")), style(*draw(under="ruled"))
    assert a["underline"]["value"] is True and abs(a["font_size_px"]["value"] - 40) < 5
    assert b["underline"]["value"] is False


def test_italic(style):
    s = style(*draw(shear=np.tan(np.radians(12))))
    assert s["italic"]["value"] is True and abs(s["slant_deg"]["value"] - 12) < 2.5
    assert abs(style(*draw(shear=np.tan(np.radians(-12))))["slant_deg"]["value"] + 12) < 2.5


def test_light_on_dark(style):
    s = style(*draw(fg="#F8F8F0", bg="#102040"))
    assert near(s["text_color"]["value"], "#F8F8F0", 20) and near(s["background_color"]["value"], "#102040", 4)


def test_nothing_to_measure(style):
    img = np.full((100, 200, 3), 200, np.uint8)
    s = style(img, np.float32([[10, 10], [100, 10], [100, 40], [10, 40]]), "text")
    assert all(v["status"] == "unknown" for v in s.values())
    s = style(img, np.float32([[10, 10], [14, 10], [14, 13], [10, 13]]), "x")
    assert all(v["status"] == "unknown" for v in s.values())

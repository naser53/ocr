"""The real models on a small drawn page. Skipped until scripts/fetch_models.sh has run."""
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ocr_service.geometry import angle, angle_diff
from ocr_service.result import build

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, "det.onnx")), reason="models not downloaded")
TEXT = ["Special offer this week", "Order number 48213", "Please call before 5 PM"]


@pytest.fixture(scope="module")
def engine():
    from ocr_service.engines.ppocr import PPOCR
    return PPOCR(MODELS)


def page():
    im = Image.new("RGB", (800, 800), "white")
    d = ImageDraw.Draw(im)
    for i, t in enumerate(TEXT):
        d.text((120, 300 + 60 * i), t, fill="black", font=ImageFont.load_default(40))
    return im


@pytest.mark.parametrize("a", [0, 30, 90, 180, -120])
def test_reads_turned_page(engine, a):
    img = np.asarray(page().rotate(-a, fillcolor="white", resample=Image.BICUBIC))[:, :, ::-1]
    r = build(engine(img), img.shape)
    assert [x["text"] for x in r["lines"]] == TEXT and len(r["blocks"]) == 1
    assert abs(angle_diff(r["image"]["angle"], a)) < 0.5
    assert all(abs(angle_diff(angle(x["polygon"]), a)) < 0.5 for x in r["lines"])
    assert [w["text"] for w in r["lines"][1]["words"]] == ["Order", "number", "48213"]


def test_blank(engine):
    r = build(engine(np.full((300, 400, 3), 255, np.uint8)), (300, 400, 3))
    assert r["text"] == "" and r["lines"] == r["blocks"] == [] and r["image"]["angle"] is None

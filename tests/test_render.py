import cv2
import numpy as np
import pytest

from ocr_service.render import render, base_direction

from test_style import draw


def item(quad, text, **kw):
    quads = quad if isinstance(quad, list) else [quad]
    return {"id": "a", "quads": quads, "text": text, "direction": "auto", "align": "start", "style": {}, "override": {}, **kw}


def ink(img, bg=(0xE0, 0xF0, 0xF0)):
    return np.abs(img.astype(int) - np.array(bg)).max(2) > 60


@pytest.mark.parametrize("turn", [0, 30, 90, 180, -120])
def test_erase_leaves_plain_background(turn):
    img, q, _ = draw(turn=turn)
    r = render(img, [item(q, "")])
    assert r[0]["status"] == "erased"
    assert np.abs(img.astype(int) - np.array([0xE0, 0xF0, 0xF0])).max() <= 12


@pytest.mark.parametrize("turn", [0, 30, 90, 180, -120])
def test_same_text_lands_on_the_old_one(turn):
    img, q, t = draw(turn=turn)
    old = ink(img)
    r = render(img, [item(q, t)])
    new = ink(img)
    assert r[0]["status"] in ("ok", "shrunk") and abs(r[0]["font_size_px"] - 40) < 5
    a, b = (cv2.minAreaRect(np.argwhere(x)[:, ::-1].astype(np.float32)) for x in (old, new))
    assert np.hypot(a[0][0] - b[0][0], a[0][1] - b[0][1]) < 6
    assert abs(max(a[1]) - max(b[1])) < 0.12 * max(a[1])


def test_gradient_background_survives():
    img, q, t = draw(bg="#FFFFFF", fg="#000000")
    slope = np.linspace(0.5, 1, 900)[None, :, None]
    img = (img * slope).astype(np.uint8)
    render(img, [item(q, "")])
    assert np.abs(img - 255 * slope).max() < 14


def test_long_text_shrinks_then_overflows():
    img, q, _ = draw()
    assert render(img.copy(), [item(q, "x " * 40)])[0]["status"] == "shrunk"
    r = render(img.copy(), [item(q, "long words here " * 40)])[0]
    assert r["status"] == "overflow" and r["font_size_px"] == 8


def test_paragraph_wraps_over_its_lines():
    img = np.full((400, 700, 3), 255, np.uint8)
    lines = [np.float32([[50, y], [w, y], [w, y + 36], [50, y + 36]]) for y, w in ((50, 600), (100, 640), (150, 300))]
    r = render(img, [item(lines, "این یک متن فارسی چندکلمه‌ای است که باید روی چند خط شکسته شود و از راست شروع کند")])
    assert r[0]["status"] == "ok"
    dark = img.min(2) < 128
    for y in (50, 100):
        xs = np.flatnonzero(dark[y:y + 36].any(0))
        assert 625 < xs.max() < 650  # both start at the same right edge


def test_align_and_overrides():
    img = np.full((200, 600, 3), 255, np.uint8)
    q = np.float32([[100, 60], [500, 60], [500, 110], [100, 110]])
    where = {}
    for align in ("start", "center", "end"):
        a = img.copy()
        render(a, [item(q, "Hi", align=align, override={"text_color": "#0000FF", "background_color": "#FFFF00"})])
        assert tuple(a[62, 300]) == (0, 255, 255)
        where[align] = np.flatnonzero((a[:, :, 2] < 100).any(0)).mean()
    assert where["start"] < 160 < 280 < where["center"] < 320 < 440 < where["end"]


def test_missing_glyphs_are_reported_and_left_out():
    img = np.full((200, 600, 3), 255, np.uint8)
    q = np.float32([[100, 60], [500, 60], [500, 110], [100, 110]])
    assert render(img.copy(), [item(q, "سلام 漢")])[0]["missing_glyphs"] == ["漢"]
    r = render(img, [item(q, "漢")])[0]
    assert r["status"] == "erased" and img.min() == 255


def test_direction_and_edges():
    assert base_direction("سلام x") == base_direction("۱۲۳") == base_direction("- سلام") == "rtl"
    assert base_direction("Hi سلام") == base_direction("123") == "ltr"
    img = np.full((60, 60, 3), 255, np.uint8)
    for q in ([[-20, -10], [40, -10], [40, 20], [-20, 20]], [[70, 70], [100, 70], [100, 90], [70, 90]]):
        render(img, [item(np.float32(q), "test")])

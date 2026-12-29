import numpy as np
import pytest

from ocr_service import layout
from ocr_service.config import ConfigError, read_keys
from ocr_service.engines.ppocr import logical
from ocr_service.geometry import angle, order_quad, size
from ocr_service.text import clean, language, script


def box(x, y, w, h=30, a=0.0):
    t = np.radians(a)
    r = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return np.float32(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) @ r)


@pytest.mark.parametrize("a", range(-85, 91, 5))
def test_order_quad_any_start_and_direction(a):
    q = box(100, 50, 300, 40, a)
    for k in range(4):
        for p in (np.roll(q, k, 0), np.roll(q, k, 0)[::-1]):
            assert np.allclose(order_quad(p), q, atol=1e-2)
    assert abs(angle(q) - a) < 1e-3 and np.allclose(size(q), (300, 40), atol=1e-2)


def text(chars):
    return "".join(c[0] for c in logical([(c, 1, 0) for c in chars]))


def test_logical_order():
    assert text("ایند مالس") == "سلام دنیا"
    assert text("ناموت ۲۵۰ تمیق") == "قیمت ۲۵۰ تومان"
    assert text("۱۴۰۵/۳۲۷ هرامش") == "شماره ۱۴۰۵/۳۲۷"
    assert text("بوخ .مالس") == "سلام. خوب"


def test_columns_and_blocks():
    left = [box(10, y, 300) for y in (10, 50, 90)]
    right = [box(400, y, 300) for y in (10, 50, 90)]
    q = [v for p in zip(left, right) for v in p]
    assert layout.blocks(q, [False] * 6) == [[0, 2, 4], [1, 3, 5]]
    assert layout.blocks(q, [True] * 6) == [[1, 3, 5], [0, 2, 4]]


def test_blocks_same_when_page_is_turned():
    def page(a):
        return [box(x, y, 300, 30, a) for y in (10, 50, 90) for x in (10, 400)]
    for a in (0, 33, 90, -120, 180):
        assert layout.blocks(page(a), [False] * 6) == [[0, 2, 4], [1, 3, 5]]


def test_perspective_lines_stay_in_order():
    """Each line starts lower and climbs more steeply than the one above; lengths differ."""
    q = [box(10, 100 + 40 * i, 200 if i % 2 else 600, 24, -5 - i) for i in range(8)]
    assert layout.blocks(q, [False] * 8) == [list(range(8))]


def test_same_row_order():
    q = [box(10, 10, 700), box(400, 52, 300), box(10, 50, 200), box(10, 90, 700)]
    assert layout.blocks(q, [False] * 4) == [[0, 2, 1, 3]]
    assert layout.blocks(q, [True] * 4) == [[0, 1, 2, 3]]


@pytest.mark.parametrize("a", [0, 20, -70, 170])
def test_merge_fragments(a):
    q = [box(10, 10, 200, 30, a), box(225, 12, 100, 28, a), box(600, 10, 100, 30, a), box(10, 50, 300, 30, a)]
    got = layout.merge_fragments(q)
    assert sorted(n for _, n in got) == [1, 1, 2]
    joined = next(m for m, n in got if n == 2)
    assert np.allclose(joined, box(10, 10, 315, 30, a), atol=0.1)


def test_empty_page():
    assert layout.blocks([], []) == [] and layout.merge_fragments([]) == [] and layout.main_angle([]) is None


def test_text():
    assert clean("كتاب ٢٥ ميز") == "کتاب ۲۵ میز" and clean("كتاب", arabic=True) == "كتاب"
    assert clean("Order 48213") == "Order 48213"
    assert language("گفتگو با پدر") == "fa" and language("هذا الكتاب في البيت") == "ar"
    assert language("Welcome to the store") == "en" and language("سلام") == "und"
    assert script("۱۲۳") == "Arab" and script("123") == "Zyyy"


def test_keys():
    assert read_keys("# c\ngap: 0123456789abcdef,b:0123456789abcdeg\n") == {"gap": "0123456789abcdef", "b": "0123456789abcdeg"}
    for bad in ("gap:short", "0123456789abcdefgh", "a:0123456789abcdef,b:0123456789abcdef", "a:0123456789abcdef,a:0123456789abcdeg"):
        with pytest.raises(ConfigError):
            read_keys(bad)

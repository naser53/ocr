import base64
import http.server
import io
import json
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ocr_service.app import create_app
from ocr_service.config import Config
from ocr_service.engines.base import Line, Word
from ocr_service.engines.handwriting import Handwriting, upright
from ocr_service.style import unknown_style, value

GAP, CHAT, ADMIN = "gap-key-0123456789", "chat-key-0123456789", "admin-key-0123456789"
AUTH = {"Authorization": f"Bearer {GAP}"}


def quad(x0, y0, x1, y1):
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


class Fake:
    name, model = "paddle", "fake"

    def __init__(self):
        self.calls, self.hold, self.fail = 0, None, None

    def __call__(self, img, merge=True, check=lambda: None):
        self.calls += 1
        self.shape = img.shape
        if self.fail:
            raise self.fail
        while self.hold and not self.hold.is_set():
            time.sleep(0.01)
            check()
        q = quad(620, 80, 980, 140)
        return [Line(q, [Word("سلام", 0.95, quad(820, 80, 980, 140)), Word("دنیا", 0.93, quad(620, 80, 790, 140))], 0.94)]


def image(fmt="PNG", size=(1080, 720), **kw):
    b = io.BytesIO()
    Image.new(kw.pop("mode", "RGB"), size, kw.pop("color", "white")).save(b, fmt, **kw)
    return b.getvalue()


@pytest.fixture
def make(tmp_path):
    open_clients = []

    def f(**kw):
        engine = Fake()
        cfg = Config(**{"keys": {"gap": GAP, "chatalk": CHAT}, "admin_key": ADMIN, "data": str(tmp_path), **kw})
        c = TestClient(create_app(cfg, lambda _: {"paddle": engine}, lambda _: lambda img, quad, text: {**unknown_style(), "bold": value(True, 0.8)}), raise_server_exceptions=False)
        c.__enter__()
        open_clients.append(c)
        while c.get("/v1/health").status_code != 200:
            time.sleep(0.01)
        return c, engine
    yield f
    for c in open_clients:
        c.__exit__(None, None, None)


def post(c, path="/v1/ocr", data=None, options=None, headers=AUTH):
    return c.post(path, headers=headers, files={"image": ("x.png", data if data is not None else image())},
                  data={} if options is None else {"options": options if isinstance(options, str) else json.dumps(options)})


def check_error(r, status, code, retryable=False):
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error"]["code"] == code and body["error"]["retryable"] is retryable and body["error"]["message"]
    assert body["api_version"] == "1" and body["request_id"] == r.headers["x-request-id"]


def test_extract(make):
    c, _ = make()
    r = post(c, "/v1/extract").json()
    assert r["text"] == "سلام دنیا" and r["cached"] is False and r["engine"] == {"name": "paddle", "model": "fake"}


def test_ocr_shape(make):
    c, _ = make()
    r = post(c).json()
    assert r["image"] == {"width": 1080, "height": 720, "angle": 0.0}
    line = r["lines"][0]
    assert line["polygon"] == [[620, 80], [980, 80], [980, 140], [620, 140]] and line["angle"] == 0
    assert (line["id"], line["block"], line["script"], line["direction"]) == ("l1", "b1", "Arab", "rtl")
    assert [w["text"] for w in line["words"]] == ["سلام", "دنیا"] and line["words"][0]["polygon_source"] == "estimated"
    assert line["style"]["bold"] == {"status": "ok", "value": True, "confidence": 0.8}
    assert line["style"]["font_name"] == {"status": "unknown", "value": None, "confidence": 0.0}
    assert r["blocks"][0]["lines"] == ["l1"] and r["blocks"][0]["text"] == "سلام دنیا"
    r = post(c, options={"words": False, "style": False}).json()
    assert r["lines"][0]["words"] == [] and r["lines"][0]["style"] is None


def test_cache_is_per_key_and_optional(make):
    c, e = make()
    assert [post(c).json()["cached"] for _ in range(2)] == [False, True] and e.calls == 1
    assert post(c, headers={"Authorization": f"Bearer {CHAT}"}).json()["cached"] is False
    assert post(c, options={"cache": False}).json()["cached"] is False
    assert post(c, options={"words": False}).json()["cached"] is False
    assert e.calls == 4


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": f"Basic {GAP}"},
                                     {"Authorization": "Bearer "}, {"Authorization": f"Bearer {ADMIN}"}])
def test_unauthorized(make, headers):
    check_error(post(make()[0], headers=headers), 401, "unauthorized")


def test_bad_requests(make):
    c, e = make()
    check_error(c.post("/v1/ocr", headers=AUTH), 400, "invalid_request")
    check_error(c.post("/v1/ocr", headers=AUTH, json={}), 400, "invalid_request")
    check_error(c.post("/v1/ocr", headers=AUTH, data={"image": "text"}, files={"x": b""}), 400, "invalid_request")
    check_error(c.post("/v1/ocr", headers=AUTH, files={"image": image()}, data={"option": "{}"}), 400, "invalid_request")
    for o in ("{", "[]", {"typo": 1}, {"words": "yes"}, {"engine": "tesseract"}):
        check_error(post(c, options=o), 400, "invalid_options")
    check_error(post(c, "/v1/extract", options={"words": True}), 400, "invalid_options")
    check_error(post(c, options={"engine": "nvidia-ocr"}), 400, "engine_not_supported")
    check_error(c.get("/v1/nothing"), 404, "not_found")
    check_error(c.get("/v1/ocr"), 405, "method_not_allowed")
    assert e.calls == 0


def test_bad_images(make):
    c, _ = make(max_bytes=200_000, max_pixels=1_000_000)
    check_error(post(c, data=b"hello"), 415, "unsupported_format")
    check_error(post(c, data=b""), 400, "invalid_image")
    check_error(post(c, data=image("GIF")), 415, "unsupported_format")
    check_error(post(c, data=image("PNG", (500, 500), color="red")[:300]), 400, "invalid_image")
    check_error(post(c, data=image(size=(2000, 2000))), 413, "image_too_large")
    check_error(post(c, data=b"x" * 200_001), 413, "image_too_large")
    check_error(post(c, data=b"x" * 3_000_000), 413, "image_too_large")


def test_exif_rotation_and_alpha(make):
    c, e = make()
    ex = Image.Exif()
    ex[274] = 6
    assert post(c, data=image("JPEG", (300, 100), exif=ex)).json()["image"]["width"] == 100
    assert e.shape == (300, 100, 3)
    for mode in ("RGBA", "LA", "L", "P", "1"):
        assert post(c, data=image(mode=mode, color=0)).status_code == 200


def test_busy_and_timeout(make):
    c, e = make(max_waiting=1, timeout=1.0)
    e.hold = threading.Event()
    got = []
    ts = [threading.Thread(target=lambda: got.append(post(c, options={"cache": False}))) for _ in range(2)]
    for t in ts:
        t.start()
    while c.get("/v1/health").json()["queue"]["waiting"] < 1:
        time.sleep(0.01)
    h = c.get("/v1/health")
    assert h.status_code == 200 and h.json()["accepting"] is False
    r = post(c)
    check_error(r, 503, "busy", True)
    assert r.headers["retry-after"]
    for t in ts:
        t.join()
    for r in got:
        check_error(r, 504, "timeout", True)
    e.hold.set()
    time.sleep(0.1)
    assert c.get("/v1/health").json()["queue"] == {"running": 0, "waiting": 0, "max_waiting": 1}
    assert post(c).status_code == 200


def test_internal_error_hides_details(make):
    c, e = make()
    e.fail = RuntimeError("secret path")
    r = post(c)
    check_error(r, 500, "internal_error", True)
    assert "secret" not in r.text


def test_usage(make):
    c, _ = make()
    post(c), post(c, "/v1/extract"), post(c, options="{")
    r = c.get("/v1/usage", headers=AUTH).json()
    assert r["limit"] is None and [k["name"] for k in r["keys"]] == ["gap"]
    assert {k: r["keys"][0]["days"][0][k] for k in ("extract", "ocr", "render", "errors")} == {
        "extract": 1, "ocr": 2, "render": 0, "errors": 1}
    r = c.get("/v1/usage", headers={"Authorization": f"Bearer {ADMIN}"}).json()
    assert [k["name"] for k in r["keys"]] == ["gap", "chatalk"]
    check_error(c.get("/v1/usage?from=yesterday", headers=AUTH), 400, "invalid_request")
    check_error(c.get("/v1/usage"), 401, "unauthorized")


def test_status_page(make):
    c, _ = make()
    post(c)
    check_error(c.get("/status"), 401, "unauthorized")
    basic = lambda k: {"Authorization": "Basic " + base64.b64encode(f"admin:{k}".encode()).decode()}
    assert c.get("/status", headers=basic(GAP)).status_code == 401
    r = c.get("/status", headers=basic(ADMIN))
    assert r.status_code == 200 and "gap" in r.text and GAP not in r.text


def test_not_ready(tmp_path):
    def broken(_):
        raise RuntimeError
    with TestClient(create_app(Config(keys={"gap": GAP}, data=str(tmp_path)), broken, lambda _: None)) as c:
        time.sleep(0.1)
        r = c.get("/v1/health")
        assert r.status_code == 503 and r.json()["status"] == "error"
        check_error(post(c), 503, "starting", True)


BOX = [[620, 80], [980, 80], [980, 140], [620, 140]]


def test_render(make):
    c, _ = make()
    item = {"id": "a", "polygon": BOX, "text": "سلام", "override": {"text_color": "#FF0000"},
            "style": {**unknown_style(), "bold": value(True, 0.8)}}
    r = post(c, "/v1/render", options={"items": [item, {"id": "b", "polygon": [[10, 10], [90, 10], [90, 40], [10, 40]], "text": ""}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [x["status"] for x in body["items"]] == ["ok", "erased"] and body["items"][1]["font_size_px"] is None
    im = Image.open(io.BytesIO(base64.b64decode(body["image"]["data_base64"])))
    assert im.format == "PNG" and im.size == (1080, 720) == (body["image"]["width"], body["image"]["height"])
    a = np.asarray(im).astype(int)
    ys, xs = np.nonzero(a[:, :, 1] < 100)
    assert len(xs) > 100 and xs.min() > 700 and 960 < xs.max() < 985 and ys.min() > 75 and ys.max() < 150  # starts at the right
    for fmt in ("png", "jpeg", "webp"):
        r = post(c, "/v1/render", options={"items": [item], "response": "image", "output_format": fmt})
        assert r.headers["content-type"] == "image/" + fmt and Image.open(io.BytesIO(r.content)).format == fmt.upper()
        assert r.headers["x-request-id"]
    day = c.get("/v1/usage", headers=AUTH).json()["keys"][0]["days"][0]
    assert day["render"] == 4 and day["errors"] == 0


@pytest.mark.parametrize("change", [
    {"text": "a\nb"}, {"polygon": BOX[:3]}, {"polygon": None}, {"lines": [BOX]}, {"override": {"text_color": "red"}},
    {"override": {"font_size_px": 0}}, {"override": {"slant_deg": 3}}, {"style": {"bold": True}}, {"align": "left"},
    {"polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}, {"polygon": [[0, 0], [90, 90], [90, 0], [0, 90]]},
    {"polygon": [[0, 0], [1e9, 0], [1e9, 50], [0, 50]]}, {"text": None}, {"x": 1}])
def test_render_rejects(make, change):
    c, _ = make()
    check_error(post(c, "/v1/render", options={"items": [{"id": "a", "polygon": BOX, "text": "x", **change}]}), 400, "invalid_options")


def test_render_needs_items_with_own_ids(make):
    c, _ = make()
    check_error(post(c, "/v1/render", options={}), 400, "invalid_options")
    item = {"id": "a", "polygon": BOX, "text": "x"}
    check_error(post(c, "/v1/render", options={"items": [item, item]}), 400, "invalid_options")
    check_error(post(c, "/v1/render", options={"items": [item]}, headers={}), 401, "unauthorized")


class Llm(http.server.BaseHTTPRequestHandler):
    """A llama.cpp server: streams the words of `said`."""
    said, end, status, asked = ["Hello, ", "Zach"], "stop", 200, []

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        type(self).asked.append(Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))).size)
        self.send_response(self.status)
        self.end_headers()
        for w in self.said:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": w}, "finish_reason": None}]}).encode() + b"\n\n")
        if self.end:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": self.end}]}).encode() + b"\n\ndata: [DONE]\n\n")

    def log_message(self, *a):
        pass


@pytest.fixture
def slow(tmp_path):
    kind = type("L", (Llm,), {"asked": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), kind)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fast = Fake()
    engine = Handwriting(f"http://127.0.0.1:{server.server_port}", fast, 20)
    cfg = Config(keys={"gap": GAP}, data=str(tmp_path), slow_waiting=0)
    with TestClient(create_app(cfg, lambda _: {"paddle": fast, "handwriting": engine}, lambda _: None), raise_server_exceptions=False) as c:
        while c.get("/v1/health").status_code != 200:
            time.sleep(0.01)
        yield c, kind, fast
    server.shutdown()
    server.server_close()


HAND = {"engine": "handwriting", "cache": False}


def test_handwriting(slow):
    c, llm, fast = slow
    assert c.get("/v1/health").json()["handwriting"] == {"ready": True, "running": 0, "waiting": 0}
    r = post(c, "/v1/extract", image(size=(2000, 1000)), HAND).json()
    assert (r["text"], r["truncated"], r["engine"]["name"]) == ("Hello, Zach", False, "handwriting")
    assert llm.asked == [(1024, 512)]
    llm.end = "length"
    assert post(c, "/v1/extract", options=HAND).json()["truncated"] is True
    assert post(c, "/v1/ocr", options=HAND).json()["error"]["code"] == "engine_not_supported"


def test_handwriting_needs_lines(slow, monkeypatch):
    c, llm, fast = slow
    monkeypatch.setattr(Fake, "__call__", lambda self, img, merge=True, check=None: [])
    assert post(c, "/v1/extract", options=HAND).json()["text"] == ""
    assert llm.asked == []


@pytest.mark.parametrize("change", [{"status": 500}, {"end": None}])
def test_handwriting_failure(slow, change):
    c, llm, _ = slow
    for k, v in change.items():
        setattr(llm, k, v)
    assert post(c, "/v1/extract", options=HAND).json()["error"]["code"] == "engine_error"


def test_handwriting_is_not_everywhere(make):
    c, _ = make()
    assert post(c, "/v1/extract", options=HAND).json()["error"]["code"] == "engine_not_supported"
    assert "handwriting" not in c.get("/v1/health").json()


def test_handwriting_does_not_block_the_fast_engine(slow):
    c, llm, fast = slow
    gate = threading.Event()
    wait = llm.do_POST
    llm.do_POST = lambda self: (gate.wait(10), wait(self))[1]
    t = threading.Thread(target=lambda: post(c, "/v1/extract", options=HAND))
    t.start()
    while not c.get("/v1/health").json()["handwriting"]["running"]:
        time.sleep(0.01)
    assert post(c, "/v1/extract").status_code == 200
    assert post(c, "/v1/extract", options=HAND).json()["error"]["code"] == "busy"
    gate.set()
    t.join()


@pytest.mark.parametrize("a", [20, 90, 180, -90])
def test_upright(a):
    img = np.full((600, 800, 3), 255, np.uint8)
    cv2.putText(img, "HELLO", (200, 320), 0, 3, (0, 0, 0), 8)
    m = cv2.getRotationMatrix2D((400, 300), -a, 1)  # turned clockwise by a
    turned = cv2.warpAffine(img, m, (800, 600), borderValue=(255, 255, 255))
    q = (quad(200, 250, 480, 330) @ m[:, :2].T + m[:, 2]).astype(np.float32)
    out = upright(turned, [q])
    ys, xs = np.where(out[:, :, 0] < 128)
    assert 200 < np.ptp(xs) and np.ptp(ys) < 90
    ref = img[230:350, 180:500]
    assert cv2.matchTemplate(out, ref[20:100, 20:300], cv2.TM_CCOEFF_NORMED).max() > 0.85

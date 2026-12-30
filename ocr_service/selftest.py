"""Send a drawn picture to the running service and check the answer. Usage: python -m ocr_service.selftest [handwriting]"""
import difflib
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .style import FONT

TEXT = "Hello OCR 2026"
PAGE = """Dear friends,
this page is only here to see how long
a letter of ten lines takes to read.
The rain stopped early this morning,
so we walked along the river and found
seven small boats near the old bridge.
Nobody was there except a grey cat.
Please bring some bread and apples
when you visit us on Thursday.
Many greetings from the garden"""


def main():
    url, slow = f"http://127.0.0.1:{Config.from_env().port}", sys.argv[1:] == ["handwriting"]
    if slow:
        im = Image.new("RGB", (768, 1024), "white")
        ImageDraw.Draw(im).multiline_text((40, 60), PAGE, "black", ImageFont.truetype(FONT, 36), spacing=40)
    else:
        im = Image.new("RGB", (640, 160), "white")
        ImageDraw.Draw(im).text((320, 80), TEXT, "black", ImageFont.truetype(FONT, 56), anchor="mm")
    b = io.BytesIO()
    im.save(b, "PNG")
    body = (b'--x\r\nContent-Disposition: form-data; name="options"\r\n\r\n'
            + json.dumps({"cache": False, **({"engine": "handwriting"} if slow else {})}).encode() + b'\r\n'
            b'--x\r\nContent-Disposition: form-data; name="image"; filename="t.png"\r\n\r\n' + b.getvalue() + b"\r\n--x--\r\n")
    key = next(iter(Config.from_env().keys.values()))
    r = urllib.request.Request(url + ("/v1/extract" if slow else "/v1/ocr"), body, {
        "Authorization": "Bearer " + key, "Content-Type": "multipart/form-data; boundary=x"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=900 if slow else 90) as f:
        got = json.load(f)
    if slow:
        alike = difflib.SequenceMatcher(None, PAGE.split(), got["text"].split(), False).ratio()
        print(f"read a letter of ten lines in {got['duration_ms'] / 1000:.0f} seconds, {alike:.0%} right")
        sys.exit(alike < 0.8)
    text = " ".join(x["text"] for x in got["lines"])
    print(f"read {text!r} in {got['duration_ms']} ms")
    sys.exit(text != TEXT)


if __name__ == "__main__":
    main()

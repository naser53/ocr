"""Send a drawn picture to the running service and check the answer. Usage: python -m ocr_service.selftest [URL]"""
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .style import FONT

TEXT = "Hello OCR 2026"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else f"http://127.0.0.1:{Config.from_env().port}"
    im = Image.new("RGB", (640, 160), "white")
    ImageDraw.Draw(im).text((320, 80), TEXT, "black", ImageFont.truetype(FONT, 56), anchor="mm")
    b = io.BytesIO()
    im.save(b, "PNG")
    body = (b'--x\r\nContent-Disposition: form-data; name="options"\r\n\r\n{"cache": false}\r\n'
            b'--x\r\nContent-Disposition: form-data; name="image"; filename="t.png"\r\n\r\n' + b.getvalue() + b"\r\n--x--\r\n")
    key = next(iter(Config.from_env().keys.values()))
    r = urllib.request.Request(url + "/v1/ocr", body, {
        "Authorization": "Bearer " + key, "Content-Type": "multipart/form-data; boundary=x"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=90) as f:
        got = json.load(f)
    text = " ".join(x["text"] for x in got["lines"])
    print(f"read {text!r} in {got['duration_ms']} ms")
    sys.exit(text != TEXT)


if __name__ == "__main__":
    main()

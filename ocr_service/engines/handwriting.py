"""Slow and exact reading of handwriting by a vision language model (llama.cpp server) on the same machine.

It gives text only, no places. Such a model invents text when a picture is empty or turned, so the fast engine looks
first: no lines, no text; and the picture is turned level before the model sees it."""
import base64
import http.client
import json
import urllib.parse

import cv2
import numpy as np

from .. import layout
from ..geometry import size
from ..image import encode
from .base import EngineError

PROMPT = ("Transcribe all text in this image exactly as written, line by line. Keep spelling mistakes. "
          "Output only the text.")
SIDE = 896  # as exact as 1024 on six real pictures and a quarter faster; much smaller ones get invented sentences
MAX_TOKENS = 1500


def upright(img, quads):
    """The picture with its lines level; when it has to be turned, cut to the text."""
    a = layout.main_angle(quads)
    if a is None or abs(a) < 3:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
    p = np.float32(quads).reshape(-1, 2) @ m[:, :2].T + m[:, 2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ m[:, :2].T + m[:, 2]
    room = 1.5 * float(np.median([size(q)[1] for q in quads]))
    lo = np.maximum(p.min(0) - room, corners.min(0))
    hi = np.minimum(p.max(0) + room, corners.max(0))
    m[:, 2] -= lo
    return cv2.warpAffine(img, m, tuple(int(np.ceil(v)) for v in np.maximum(hi - lo, 8)), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


class Handwriting:
    name, model, kinds = "handwriting", "Qwen3-VL-2B-Instruct", ("extract",)

    def __init__(self, url, fast, timeout=300.0):
        u = urllib.parse.urlsplit(url)
        self.address, self.fast, self.timeout = (u.hostname, u.port or 80), fast, timeout

    def read(self, img, check=lambda: None):
        """(text, whether it was cut off)"""
        lines = self.fast(img, check=check)
        if not lines:
            return "", False
        img = upright(img, [x.quad for x in lines])
        k = SIDE / max(img.shape[:2])
        if k < 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        check()
        return self.ask(img, check)

    def ask(self, img, check):
        picture = "data:image/jpeg;base64," + base64.b64encode(encode(img, "jpeg", 92)).decode()
        body = json.dumps({"stream": True, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": picture}}, {"type": "text", "text": PROMPT}]}]})
        out, end = [], None
        c = http.client.HTTPConnection(*self.address, timeout=self.timeout)
        try:  # streamed, because closing the connection is what stops the model when the time is up
            c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise EngineError(f"the model server answered {r.status}: {r.read(300)!r}")
            for row in r:
                check()
                if not row.startswith(b"data: {"):
                    continue
                got = json.loads(row[6:])
                if "error" in got:
                    raise EngineError(f"the model server failed: {str(got['error'])[:300]}")
                for x in got.get("choices", []):
                    out.append(x.get("delta", {}).get("content") or "")
                    end = x.get("finish_reason") or end
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise EngineError(f"the model server cannot be used: {e!r}") from e
        finally:
            c.close()
        if end is None:
            raise EngineError("the model server stopped in the middle of an answer")
        return "".join(out).strip(), end == "length"

    def ready(self):
        c = http.client.HTTPConnection(*self.address, timeout=3)
        try:
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            c.close()

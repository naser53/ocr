"""Read any images and draw the boxes. Usage: python -m bench.read MODEL_DIR OUT_DIR IMAGE..."""
import os
import sys
import time

import cv2
import numpy as np

from ocr_service import layout
from ocr_service.engines.ppocr import PPOCR
from ocr_service.geometry import angle
from ocr_service.image import decode
from ocr_service.style import Style
from ocr_service.text import script

models, out, *files = sys.argv[1:]
cv2.setNumThreads(1)
ocr, style = PPOCR(models), Style(models)
for path in files:
    with open(path, "rb") as f:
        img = decode(f.read())
    t = time.perf_counter()
    res = ocr(img)
    t2 = time.perf_counter()
    for r in res:
        r.style = style(img, r.quad, r.text)
    print(f"== {os.path.basename(path)}: {len(res)} lines, {t2 - t:.1f}s + style {time.perf_counter() - t2:.2f}s")
    k = max(1, max(img.shape) // 700)
    for n, block in enumerate(layout.blocks([r.quad for r in res], [script(r.text) == "Arab" for r in res]), 1):
        print(f" block {n}")
        for i in block:
            r = res[i]
            print(f"  {r.confidence:.2f} {angle(r.quad):7.2f}° {r.text}")
            print("       ", " ".join(f"{k}={v['value']}({v['confidence']})" for k, v in r.style.items() if v["status"] == "ok"))
            for w in r.words:
                cv2.polylines(img, [np.int32(w.quad)], True, (0, 150, 0), k)
        q = layout.hull_quad([res[i].quad for i in block])
        cv2.polylines(img, [np.int32(q)], True, (0, 0, 255), k)
        cv2.putText(img, str(n), tuple(int(v) for v in q[0]), 0, k * 0.8, (255, 0, 0), k * 2)
    cv2.imwrite(f"{out}/{os.path.splitext(os.path.basename(path))[0]}_boxes.png", img)

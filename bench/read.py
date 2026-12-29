"""Read any images and draw the boxes. Usage: read.py MODEL_DIR OUT_DIR IMAGE...
MODEL_DIR also needs en.onnx (en_pp-ocrv5_mobile_rec) and en.txt (ppocrv5_en_dict)."""
import os
import sys
import time

import cv2
import numpy as np

from ppocr import PPOCR, angle

models, out, *files = sys.argv[1:]
cv2.setNumThreads(1)
ocr = PPOCR(f"{models}/pp-ocrv5_mobile_det.onnx", f"{models}/arabic_pp-ocrv5_mobile_rec.onnx",
            f"{models}/arabic_dict.txt", latin=f"{models}/en.onnx", latin_chars=f"{models}/en.txt")
for path in files:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3 and img.shape[2] == 4:  # transparent parts become white
        a = img[..., 3:] / 255
        img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    t = time.perf_counter()
    res = ocr(img)
    print(f"== {path}: {len(res)} lines, {time.perf_counter() - t:.1f}s")
    k = max(1, max(img.shape) // 500)
    for q, text, conf in res:
        print(f"  {conf:.2f} {angle(q):7.2f}° {text}")
        cv2.polylines(img, [np.int32(q)], True, (0, 0, 255), k)
        cv2.circle(img, tuple(int(v) for v in q[0]), 3 * k, (255, 0, 0), -1)
    cv2.imwrite(f"{out}/{os.path.splitext(os.path.basename(path))[0]}_boxes.png", img)

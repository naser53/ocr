"""Benchmark. Usage: run.py MODEL_DIR SAMPLE_DIR [THREADS] [MAX_SIDE] [STRETCH] [UNCLIP] [MARGIN]"""
import json
import resource
import sys
import time
import unicodedata

import cv2

from ppocr import PPOCR


def norm(t):
    t = unicodedata.normalize("NFKC", t).translate(str.maketrans("يىك٠١٢٣٤٥٦٧٨٩", "ییک۰۱۲۳۴۵۶۷۸۹"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(t.replace("\u200c", "").split())


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(p[j] + 1, n[-1] + 1, p[j - 1] + (x != y)))
        p = n
    return p[-1]


def main():
    models, samples = sys.argv[1:3]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    side = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
    stretch = float(sys.argv[5]) if len(sys.argv) > 5 else 1.6
    unclip = float(sys.argv[6]) if len(sys.argv) > 6 else 1.5
    margin = float(sys.argv[7]) if len(sys.argv) > 7 else 0.15
    cv2.setNumThreads(threads)
    t = time.perf_counter()
    ocr = PPOCR(f"{models}/pp-ocrv5_mobile_det.onnx", f"{models}/arabic_pp-ocrv5_mobile_rec.onnx",
                f"{models}/arabic_dict.txt", threads, side, stretch, unclip, margin)
    print(f"threads={threads} max_side={side} stretch={stretch} unclip={unclip} load={time.perf_counter() - t:.2f}s")
    ocr(cv2.imread(f"{samples}/english.jpg"))  # warm-up
    print("| sample | lines found/true | CER | CER ignoring spaces | seconds |\n|---|---|---|---|---|")
    dump, cers = {}, []
    for s in json.load(open(f"{samples}/truth.json")):
        img = cv2.imread(f"{samples}/{s['name']}.jpg")
        t = time.perf_counter()
        res = ocr(img)
        dt = time.perf_counter() - t
        a, b = norm("\n".join(s["lines"])), norm("\n".join(r[1] for r in res))
        cer = dist(a, b) / len(a)
        cers.append(cer)
        a2, b2 = a.replace(" ", ""), b.replace(" ", "")
        print(f"| {s['name']} | {len(res)}/{len(s['lines'])} | {cer:.1%} | {dist(a2, b2) / len(a2):.1%} | {dt:.2f} |")
        dump[s["name"]] = [(r[1], round(r[2], 2)) for r in res]
    print(f"mean CER {sum(cers) / len(cers):.1%}")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    json.dump(dump, open(f"{samples}/result.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

"""Benchmark. Usage: python -m bench.run MODEL_DIR SAMPLE_DIR [THREADS]"""
import json
import re
import resource
import sys
import time
import unicodedata

import cv2

from ocr_service.engines.ppocr import PPOCR
from ocr_service.result import in_order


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
    cv2.setNumThreads(threads)
    t = time.perf_counter()
    ocr = PPOCR(models, threads)
    print(f"threads={threads} load={time.perf_counter() - t:.2f}s")
    ocr(cv2.imread(f"{samples}/english.jpg"))  # warm-up
    print("| sample | lines found/true | CER | CER ignoring spaces | seconds |\n|---|---|---|---|---|")
    dump, cers = {}, []
    for s in json.load(open(f"{samples}/truth.json")):
        img = cv2.imread(f"{samples}/{s['name']}.jpg")
        t = time.perf_counter()
        res = in_order(ocr(img))
        dt = time.perf_counter() - t
        a, b = norm("\n".join(s["lines"])), norm("\n".join(r.text for r in res))
        cer = dist(a, b) / len(a)
        cers.append(cer)
        a2, b2 = a.replace(" ", ""), b.replace(" ", "")
        print(f"| {s['name']} | {len(res)}/{len(s['lines'])} | {cer:.1%} | {dist(a2, b2) / len(a2):.1%} | {dt:.2f} |")
        dump[s["name"]] = [(r.text, round(r.confidence, 2)) for r in res]
    digits = [0, 0]
    for s in json.load(open(f"{samples}/truth.json")):
        got = [norm(x[0]) for x in dump[s["name"]]]
        for line in map(norm, s["lines"]):
            if re.search("[۰-۹]", line):
                digits[1] += 1
                best = min(got, key=lambda g: dist(line, g), default="")
                digits[0] += re.findall(r"\d", line) == re.findall(r"\d", best)
    print(f"lines with every Persian digit right: {digits[0]}/{digits[1]}")
    print(f"mean CER {sum(cers) / len(cers):.1%}")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    json.dump(dump, open(f"{samples}/result.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

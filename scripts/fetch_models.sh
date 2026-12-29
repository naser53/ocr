#!/usr/bin/env bash
# Download the PP-OCRv5 models from GitHub and check them. script.onnx is ours and is already in the repository.
set -euo pipefail
cd "$(dirname "$0")/../models"
release=https://github.com/GreatV/oar-ocr/releases/download/v0.3.0
dict=https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict
get() { [ -s "$1" ] || { curl -fsSL --retry 4 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
get det.onnx "$release/pp-ocrv5_mobile_det.onnx"
get ar.onnx "$release/arabic_pp-ocrv5_mobile_rec.onnx"
get en.onnx "$release/en_pp-ocrv5_mobile_rec.onnx"
get ar.txt "$dict/ppocrv5_arabic_dict.txt"
get en.txt "$dict/ppocrv5_en_dict.txt"
sha256sum -c SHA256SUMS

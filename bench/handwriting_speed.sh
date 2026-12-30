#!/usr/bin/env bash
# Which setup of the handwriting model is fastest on this server? Needs `ocr-service handwriting on`.
# Works in a temporary directory with temporary containers and removes both; the service itself is not touched.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run this with sudo."; exit 1; }
LLM=$(docker inspect -f '{{.Config.Image}}' ocr-service-llm)
W=/opt/ocr-service/llm T=$(mktemp -d /opt/ocr-service/speed.XXXXXX) C=ocr-speed-$$
trap 'docker rm -f $C >/dev/null 2>&1 || true; rm -rf "$T"' EXIT
chmod 755 "$T"
echo "Preparing (about 2 minutes)"
cat > "$T/make.py" <<'P'
import base64, io, json, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q, GGUFValueType as V
from gguf.quants import dequantize, quantize
from PIL import Image, ImageDraw, ImageFont
from ocr_service.selftest import PAGE
from ocr_service.style import FONT

def convert(src, dst, arch, to, want):
    r, w = GGUFReader(src), GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if not k.startswith("GGUF.") and k != "general.architecture":
            w.add_key_value(k, f.contents(), f.types[0], f.types[-1] if f.types[0] == V.ARRAY else None)
    for t in r.tensors:
        if want(t):
            x = np.asarray(t.data, np.float32) if t.tensor_type == Q.F16 else dequantize(t.data, t.tensor_type)
            w.add_tensor(t.name, quantize(x, to), raw_dtype=to)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

convert("/m/eyes.gguf", "/t/eyes8.gguf", "clip", Q.Q8_0, lambda t: t.tensor_type == Q.F16 and len(t.shape) == 2)
convert("/m/model.gguf", "/t/model40.gguf", "qwen3vl", Q.Q4_0, lambda t: len(t.shape) == 2 and t.name.startswith("blk."))
im = Image.new("RGB", (768, 1024), "white")
ImageDraw.Draw(im).multiline_text((40, 60), PAGE, "black", ImageFont.truetype(FONT, 36), spacing=40)
im = im.resize((576, 768), Image.LANCZOS)
b = io.BytesIO(); im.save(b, "JPEG", quality=92)
json.dump({"temperature": 0, "max_tokens": 20, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}},
    {"type": "text", "text": "Transcribe all text in this image."}]}]}, open("/t/ask.json", "w"))
P
docker run --rm --name $C --user 0 -v "$W:/m:ro" -v "$T:/t" ${SPEED_OPTIONS:-} ocr-service:current \
    sh -c 'pip install -q --root-user-action=ignore gguf==0.19.0 && PYTHONPATH=/app python /t/make.py && chmod a+r /t/*'
try() {  # NAME MODEL EYES OPTIONS...
    local name=$1 model=$2 eyes=$3; shift 3
    docker run -d --name $C --user 10001 --cap-drop ALL -v "$W:/m:ro" -v "$T:/t:ro" "$LLM" -m "$model" --mmproj "$eyes" \
        -t "$(nproc)" -np 1 -c 4096 --cache-ram 0 --no-ui --offline -lv 4 "$@" >/dev/null
    for _ in $(seq 90); do docker exec $C curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 1; done
    docker exec $C curl -fs -m 400 -H 'Content-Type: application/json' -d @/t/ask.json http://127.0.0.1:8080/v1/chat/completions > "$T/answer" || echo "  $name: failed"
    docker logs $C > "$T/log" 2>&1
    [ -e "$T/seen" ] || { grep -oE 'libggml-cpu-[a-z0-9._]+' "$T/log" | head -1 | sed 's/^/Program: /'; : > "$T/seen"; }
    printf '%-14s %s\n' "$name" "$(grep -oE 'encoded in +[0-9]+ ms|decoded .*in +[0-9]+ ms|prompt eval time = +[0-9]+|  eval time = +[0-9.]+ ms / +[0-9]+' "$T/log" | tr -s ' ' | paste -sd'|')"
    docker rm -f $C >/dev/null
}
echo "Measuring 5 setups (some minutes)"
try now         /m/model.gguf   /m/eyes.gguf
try eyes8       /m/model.gguf   /t/eyes8.gguf
try eyes8-plain /m/model.gguf   /t/eyes8.gguf -fa off
try plain       /m/model.gguf   /m/eyes.gguf  -fa off
try model40     /t/model40.gguf /t/eyes8.gguf
echo "Finished; the temporary files are gone."

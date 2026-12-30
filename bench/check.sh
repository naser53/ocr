#!/usr/bin/env bash
# Where does the time go? Reads a test page inside the service, over the local address and over HTTPS. Changes nothing.
[ "$(id -u)" = 0 ] || { echo "run this with sudo."; exit 1; }
D=/opt/ocr-service T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
echo "== Load"; uptime; free -m | sed -n 2p
docker stats --no-stream --format '{{.Name}}  cpu {{.CPUPerc}}  memory {{.MemUsage}}'
docker ps -a --format '{{.Names}}  {{.Status}}'
echo "== Test"
page() {  # each time another picture, so that no stored result answers
    docker exec -i ocr-service python - "$1" <<'P'
import io, sys
from PIL import Image, ImageDraw, ImageFont
from ocr_service.selftest import PAGE
from ocr_service.style import FONT
im = Image.new("RGB", (1080, 1378), "white")
ImageDraw.Draw(im).multiline_text((40, 60), f"{sys.argv[1]}\n{PAGE}", "black", ImageFont.truetype(FONT, 46), spacing=40)
b = io.BytesIO(); im.save(b, "JPEG", quality=92); sys.stdout.buffer.write(b.getvalue())
P
}
printf 'header = "Authorization: Bearer %s"\n' "$(head -1 "$D/config/keys" | cut -d: -f2)" > "$T/key"
ask() {  # NAME ADDRESS
    page "$1 $(date +%s%N)" > "$T/p.jpg"
    printf '%-6s ' "$1"
    curl -sS --noproxy '*' -m 70 -K "$T/key" -o "$T/answer" -w 'code %{http_code}  connect %{time_connect}s  all %{time_total}s\n' \
        -F "image=@$T/p.jpg;type=image/jpeg" --form-string 'options={"words":false,"style":false}' "$2/v1/ocr" 2>&1
    grep -o '"error".*' "$T/answer" 2>/dev/null | cut -c1-200
}
port=$(cat "$D/state/local_port" 2>/dev/null || echo 8480)
ask local "http://127.0.0.1:$port"
ask local "http://127.0.0.1:$port"
if [ -s "$D/state/ip" ]; then
    p=$(cat "$D/state/port" 2>/dev/null || echo 443)
    ask https "https://$(cat "$D/state/ip"):$p"
    ask https "https://$(cat "$D/state/ip"):$p"
fi
echo "== What Gap asked for today"
grep -m1 '^gap:' "$D/config/keys" | cut -d: -f2 | sed 's/.*/header = "Authorization: Bearer &"/' > "$T/gap"
curl -sS --noproxy '*' -m 10 -K "$T/gap" "http://127.0.0.1:$port/v1/usage" | cut -c1-600; echo
echo "== Messages of the service"; date -u +%T
docker logs -t --tail 200 ocr-service 2>&1 | cut -c12-19,31-170 | tail -8
echo "== HTTPS messages"; docker logs --tail 100 ocr-service-web 2>&1 | grep '"level":"error"' | cut -c1-220 | tail -4

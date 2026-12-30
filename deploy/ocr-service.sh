#!/usr/bin/env bash
# Install, update, check and completely remove the OCR service on a Debian or Ubuntu server.
#   ocr-service.sh install PUBLIC_IP    HTTPS on the IP address, plus a local address
#   ocr-service.sh install local        local address only
#   ocr-service.sh handwriting on|off   exact but slow reading of handwriting (Qwen3-VL 2B; 5 GB disk, 4.5 GB memory)
#   ocr-service.sh status | keys | add-key NAME | uninstall [--yes]
# Everything lives in /opt/ocr-service. What the server had before is written down first, so that uninstall removes
# only what the installation added.
set -Eeuo pipefail
trap 'echo "ERROR: stopped at line $LINENO: $BASH_COMMAND" >&2' ERR
umask 077

DIR=/opt/ocr-service
STATE=$DIR/state
NAME=ocr-service
WEB=ocr-service-web
ACME=ocr-service-acme
LLM=ocr-service-llm
NET=ocr-service
IMAGE=ocr-service
DOCKER_DIRS="/var/lib/docker /var/lib/containerd /var/lib/cni /etc/docker /etc/containerd /etc/cni /opt/containerd /opt/cni"
COMMAND=/usr/local/bin/ocr-service
REPO=${OCR_REPO:-naser53/ocr}
REF=${OCR_REF:-claude/gifted-wozniak-kq1z7b}
BASE=${OCR_BASE:-ubuntu:24.04}
CADDY=${OCR_CADDY:-caddy:2.11}
# llama.cpp b13810 (x86-64 and ARM) and the model files, each pinned by its checksum
LLM_IMAGE=ghcr.io/ggml-org/llama.cpp@sha256:78a923e719db95803ffc5d1ab7f2c34e75eaebf12aad0d22e4eeb2ecc6d1c97c
LLM_REPO=ai/qwen3-vl
LLM_MODEL=e5a6163efa0760ccf173d10d933d8ddc73f4c892f3b39ec5f281c999a1c9c8be
LLM_EYES=cd5a851d3928697fa1bd76d459d2cc409b6cf40c9d9682b2f5c8e7c6a9f9630f
LOCAL_PORT=${OCR_LOCAL_PORT:-$(cat "$STATE/local_port" 2>/dev/null || echo 8480)}

say() { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
note() { grep -qxF "$1" "$STATE/added" 2>/dev/null || printf '%s\n' "$1" >> "$STATE/added"; }  # written BEFORE the change
added() { grep -qxF "$1" "$STATE/added" 2>/dev/null; }
systemd() { [ -d /run/systemd/system ]; }
busy() { [ -n "$(ss -Hltn "sport = :$1" 2>/dev/null)" ]; }
packages() { dpkg-query -W -f '${binary:Package} ${db:Status-Abbrev}\n' | awk '$2 != "un" {print $1}' | sort; }

forward_policy() {
    local c
    for c in iptables ip6tables; do
        command -v $c >/dev/null && $c -S FORWARD 2>/dev/null | awk -v c=$c '$1 == "-P" {print c, $3}'
    done || true
}

need_root() { [ "$(id -u)" = 0 ] || die "run this with sudo."; }

start_docker() {
    docker info >/dev/null 2>&1 && return
    if systemd; then systemctl start docker; else service docker start >/dev/null; fi
    for _ in $(seq 30); do docker info >/dev/null 2>&1 && return; sleep 1; done
    die "Docker does not start."
}

preflight() {
    command -v apt-get >/dev/null || die "only Debian and Ubuntu are supported."
    case $(uname -m) in x86_64|aarch64) ;; *) die "unsupported processor: $(uname -m)" ;; esac
    local free mem
    free=$(df -Pm /opt | awk 'NR == 2 {print $4}')
    [ "$free" -ge 3000 ] || die "3 GB of free disk space is needed; there are $free MB."
    mem=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    [ "$mem" -ge 900 ] || die "about 900 MB of free memory is needed; there are $mem MB."
}

remember() {  # the server as it is now; kept from the first installation on
    [ -e "$STATE/before" ] && return
    install -d -m 755 "$DIR"
    install -d -m 700 "$STATE"
    packages > "$STATE/packages"
    apt-mark showmanual | sort > "$STATE/manual"
    local d
    for d in $DOCKER_DIRS; do
        [ -e "$d" ] && printf '%s\n' "$d"
    done > "$STATE/dirs" || true
    cat /proc/sys/net/ipv4/ip_forward > "$STATE/ip_forward"
    forward_policy > "$STATE/forward"
    getent group docker >/dev/null && : > "$STATE/docker-group"
    date -u +%FT%TZ > "$STATE/before"
}

tools() {
    local want=()
    command -v curl >/dev/null || want+=(curl ca-certificates)
    command -v ss >/dev/null || want+=(iproute2)
    command -v tar >/dev/null || want+=(tar)
    command -v docker >/dev/null || want+=(docker.io)
    if [ ${#want[@]} -gt 0 ]; then
        step "Installing ${want[*]}"
        note packages
        case " ${want[*]} " in *" docker.io "*) note docker ;; esac
        export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l
        apt-get update -qq
        apt-get install -y -qq --no-install-recommends "${want[@]}" >/dev/null
    fi
    start_docker
}

pull() {
    docker image inspect "$1" >/dev/null 2>&1 && return
    note "image $1"
    docker pull -q "$1" >/dev/null
}

fetch() {
    step "Downloading the service"
    rm -rf "$DIR/src.new"
    install -d "$DIR/src.new"
    if [ -n "${OCR_SOURCE:-}" ]; then
        tar -C "$OCR_SOURCE" --exclude=.git --exclude=data -cf - . | tar -C "$DIR/src.new" --no-same-owner -xf -
    else
        curl -fsSL --retry 4 "https://codeload.github.com/$REPO/tar.gz/$REF" |
            tar -C "$DIR/src.new" --no-same-owner --strip-components=1 -xzf -
    fi
    [ -d "$DIR/src/models" ] && cp -n "$DIR"/src/models/* "$DIR/src.new/models/" 2>/dev/null || true
    bash "$DIR/src.new/scripts/fetch_models.sh" >/dev/null
    chmod -R a+rX "$DIR/src.new"
    rm -rf "$DIR/src"
    mv "$DIR/src.new" "$DIR/src"
}

random_key() { od -An -N24 -tx1 /dev/urandom | tr -d ' \n'; }

settings() {
    install -d -m 755 "$DIR/config"
    install -d -m 700 -o 10001 -g 10001 "$DIR/data"
    if [ ! -s "$DIR/config/keys" ]; then
        : > "$STATE/new-keys"
        if [ -n "${OCR_KEYS_FROM:-}" ]; then cat "$OCR_KEYS_FROM"; else
            printf 'gap:%s\nchatalk:%s\n' "$(random_key)" "$(random_key)"
        fi > "$DIR/config/keys"
    fi
    chown 10001 "$DIR/config/keys"
    chmod 400 "$DIR/config/keys"
    if [ ! -s "$DIR/config/env" ]; then
        local n
        n=$(($(nproc) / 2))
        printf 'OCR_KEYS_FILE=/run/keys\nOCR_ADMIN_KEY=%s\nOCR_THREADS=%s\nOCR_NICE=10\n' \
            "$(random_key)" "$((n < 1 ? 1 : n > 4 ? 4 : n))" > "$DIR/config/env"
    fi
    chmod 600 "$DIR/config/env"
}

run_service() {
    docker run -d --name "$NAME" --network "$NET" --restart unless-stopped --read-only --tmpfs /tmp:size=64m \
        --cap-drop ALL --security-opt no-new-privileges --memory 1500m --cpu-shares 512 --pids-limit 256 \
        --log-opt max-size=5m --log-opt max-file=2 --env-file "$DIR/config/env" -p "127.0.0.1:$LOCAL_PORT:8080" \
        -v "$DIR/config/keys:/run/keys:ro" -v "$DIR/data:/data" "$1" >/dev/null
}

healthy() {
    for _ in $(seq 60); do
        curl -fs --noproxy '*' -m 5 "http://127.0.0.1:$LOCAL_PORT/v1/health" >/dev/null && return 0
        [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" = running ] || return 1
        sleep 1
    done
    return 1
}

service() {
    step "Building (a few minutes the first time)"
    pull "$BASE"
    docker image inspect "$IMAGE:current" >/dev/null 2>&1 && docker tag "$IMAGE:current" "$IMAGE:previous"
    note "image $IMAGE:current"
    note "image $IMAGE:previous"
    # The classic builder keeps no build cache outside the image itself.
    DOCKER_BUILDKIT=0 docker build --force-rm ${OCR_BUILD_OPTIONS:-} --build-arg "BASE=$BASE" -t "$IMAGE:current" "$DIR/src" >> "$STATE/build.log" 2>&1 ||
        { tail -n 20 "$STATE/build.log" >&2; die "building failed."; }
    docker network inspect "$NET" >/dev/null 2>&1 || { note "network $NET"; docker network create "$NET" >/dev/null; }
    step "Starting"
    note "container $NAME"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    busy "$LOCAL_PORT" && die "port $LOCAL_PORT is in use; choose another one with OCR_LOCAL_PORT."
    printf '%s\n' "$LOCAL_PORT" > "$STATE/local_port"
    run_service "$IMAGE:current"
    if ! healthy || ! docker exec "$NAME" python -m ocr_service.selftest; then
        docker logs --tail 30 "$NAME" >&2 || true
        docker rm -f "$NAME" >/dev/null
        if docker image inspect "$IMAGE:previous" >/dev/null 2>&1; then
            run_service "$IMAGE:previous"
            die "the new version does not work; the previous one is running again."
        fi
        die "the service does not work."
    fi
    docker rm -f "$ACME" >/dev/null 2>&1 || true  # web() starts it again with the new image
    if docker image inspect "$IMAGE:previous" >/dev/null 2>&1; then docker rmi "$IMAGE:previous" >/dev/null; fi
}

web() {  # HTTPS in front of the service
    local ip=$1 port tls
    if docker inspect "$WEB" >/dev/null 2>&1; then docker rm -f "$WEB" >/dev/null; fi
    # Only the real issuer: with a second one, a single hiccup would bring a self-made certificate for hours.
    port=443 tls=$'issuer acme {\n\t\t\tprofile shortlived\n\t\t\tdisable_tlsalpn_challenge\n\t\t}'
    if busy 80 || busy 443; then
        port=8443 tls='issuer internal'
        say "Ports 80/443 belong to another program on this server; it is left alone. Using port $port."
        busy "$port" && die "port $port is in use as well."
    fi
    step "HTTPS on https://$ip$([ "$port" = 443 ] || echo ":$port")"
    install -d -m 700 "$DIR/web" "$DIR/web/data" "$DIR/web/config"
    # A stored self-made certificate would be used until it expires, without trying for a real one.
    [ "$port" != 443 ] || rm -rf "$DIR/web/data/caddy/certificates/local"
    cat > "$DIR/web/Caddyfile" <<C
{
	admin off
	default_sni $ip
	$([ "$port" = 443 ] || echo "auto_https disable_redirects")
}
https://$ip:$port {
	tls {
		$tls
	}
	request_body {
		max_size 110MB
	}
	reverse_proxy $NAME:8080
}
C
    pull "$CADDY"
    note "container $WEB"
    local options=(-p "$port:$port")
    docker rm -f "$ACME" >/dev/null 2>&1 || true
    if [ "$port" = 443 ]; then
        options+=(-p 80:80 -e "HTTPS_PROXY=http://$ACME:3128")
        note "container $ACME"
        docker run -d --name "$ACME" --network "$NET" --restart unless-stopped --read-only --cap-drop ALL \
            --security-opt no-new-privileges --memory 64m --log-opt max-size=1m "$IMAGE:current" \
            python -m ocr_service.slow_proxy >/dev/null
        for _ in $(seq 30); do  # it must listen before Caddy asks
            docker exec "$ACME" python -c 'import socket; socket.create_connection(("127.0.0.1", 3128), 2)' 2>/dev/null && break
            sleep 1
        done
    fi
    docker run -d --name "$WEB" --network "$NET" --restart unless-stopped --cap-drop ALL --cap-add NET_BIND_SERVICE \
        --cap-add DAC_OVERRIDE --memory 256m --log-opt max-size=5m --log-opt max-file=2 "${options[@]}" -v "$DIR/web/Caddyfile:/etc/caddy/Caddyfile:ro" \
        -v "$DIR/web/data:/data" -v "$DIR/web/config:/config" "$CADDY" >/dev/null
    printf '%s\n' "$ip" > "$STATE/ip"
    printf '%s\n' "$port" > "$STATE/port"

    if [ "$port" != 443 ]; then
        for _ in $(seq 20); do
            curl -fsk --noproxy '*' -m 5 --connect-to "$ip:$port:127.0.0.1:$port" "https://$ip:$port/v1/health" >/dev/null && return
            sleep 1
        done
        docker logs --tail 20 "$WEB" >&2
        die "HTTPS does not answer."
    fi
    say "Waiting for the certificate; this can take up to 6 minutes."
    local try
    for try in 1 2 3 4; do
        for _ in $(seq 30); do
            trusted "$ip" "$port" && return
            grep -q '"job failed"' <<< "$(docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' "$WEB")" "$WEB" 2>&1)" && break
            sleep 3
        done
        [ "$try" = 4 ] || { say "  attempt $try did not work, trying again"; sleep 15; docker restart "$WEB" >/dev/null; }
    done
    say "No certificate yet. What happened:"
    docker logs "$WEB" 2>&1 | grep -E 'acme|obtain' | grep -v 'creating new account' | cut -c1-700 | tail -n 14
}

trusted() { curl -fs --noproxy '*' -m 5 --connect-to "$1:$2:127.0.0.1:$2" "https://$1:$2/v1/health" >/dev/null; }

show_keys() {
    say "API keys (secret):"
    sed 's/^/  /' "$DIR/config/keys"
    say "Admin key, for /status and usage (secret):"
    sed -n 's/^OCR_ADMIN_KEY=/  /p' "$DIR/config/env"
}

status() {
    [ -d "$STATE" ] || die "not installed."
    say "Service: $(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo missing)"
    curl -fs --noproxy '*' -m 5 "http://127.0.0.1:$LOCAL_PORT/v1/health" && say "" || say "The service does not answer."
    say "Address on this server:      http://127.0.0.1:$LOCAL_PORT"
    say "From containers on network $NET: http://$NAME:8080"
    if [ -s "$STATE/ip" ]; then
        local ip port url
        ip=$(cat "$STATE/ip") port=$(cat "$STATE/port")
        url=https://$ip$([ "$port" = 443 ] || echo ":$port")
        say "Address from outside:        $url"
        if trusted "$ip" "$port"; then say "Certificate: trusted everywhere."
        elif [ "$port" = 443 ]; then
            say "Certificate: not there yet, so the outside address does not work."
            say "Do not run the installation again and again: only 5 certificates per week are given out for an address."
            say "Details: sudo docker logs --tail 20 $WEB"
        else
            say "Certificate: self-made. Clients must trust this file: $DIR/web/data/caddy/pki/authorities/local/root.crt"
        fi
    fi
}

install_all() {
    local ip=${1:-}
    need_root
    case $ip in
        local) ;;
        '') die "usage: install PUBLIC_IP   or   install local" ;;
        *) [[ $ip =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "not an IP address: $ip" ;;
    esac
    preflight
    remember
    tools
    fetch
    settings
    note "file $COMMAND"
    install -m 755 "$DIR/src/deploy/ocr-service.sh" "$DIR/ocr-service"
    ln -sfn "$DIR/ocr-service" "$COMMAND"
    service
    [ "$ip" = local ] || web "$ip"
    step "Done"
    status
    if [ -e "$STATE/new-keys" ]; then show_keys; rm -f "$STATE/new-keys"; else say "The API keys are unchanged; to see them: sudo ocr-service keys"; fi
    say "Later:  sudo ocr-service status | keys | add-key NAME | handwriting on | uninstall"
}

add_key() {
    need_root
    [[ ${1:-} =~ ^[A-Za-z0-9_-]{1,40}$ ]] || die "usage: add-key NAME (letters, digits, - and _)"
    grep -q "^$1:" "$DIR/config/keys" && die "$1 already has a key."
    printf '%s:%s\n' "$1" "$(random_key)" >> "$DIR/config/keys"
    docker restart "$NAME" >/dev/null
    healthy || die "the service does not start."
    grep "^$1:" "$DIR/config/keys"
}

model_file() {  # CHECKSUM NAME
    local to=$DIR/llm/$2 token
    [ -s "$to" ] && return
    if [ -s "$to.part" ] && echo "$1  $to.part" | sha256sum -c --status; then mv "$to.part" "$to"; chmod 644 "$to"; return; fi
    token=$(curl -fsSL --retry 4 "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$LLM_REPO:pull" |
        sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
    curl -fsSL --retry 4 -C - -H "Authorization: Bearer $token" -o "$to.part" "https://registry-1.docker.io/v2/$LLM_REPO/blobs/sha256:$1" ||
        die "the download of the model broke off; run the same command again, it goes on from there."
    if ! echo "$1  $to.part" | sha256sum -c --status; then rm -f "$to.part"; die "the model file is damaged; run the same command again."; fi
    chmod 644 "$to.part"
    mv "$to.part" "$to"
}

fast_file() {  # CHECKSUM NAME: downloads it and stores it in the format that is fastest here (ocr_service/shrink.py)
    local dir=$DIR/llm
    [ -s "$dir/fast-$2.gguf" ] && return
    model_file "$1" "$2.gguf"
    # shellcheck disable=SC2086
    docker run --rm --user 0 -v "$dir:/m" ${OCR_RUN_OPTIONS:-} "$IMAGE:current" sh -c \
        "pip install -q --root-user-action=ignore --disable-pip-version-check gguf==0.19.0 && PYTHONPATH=/app python -m ocr_service.shrink /m/$2.gguf /m/fast-$2.gguf $2" ||
        { rm -f "$dir/fast-$2.gguf.part"; die "preparing the model failed; run the same command again."; }
}

restart_service() {  # with the settings as they are now
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    run_service "$IMAGE:current"
    healthy || die "the service does not start."
}

handwriting_off() {
    docker rm -f "$LLM" >/dev/null 2>&1 || true
    rm -rf "$DIR/llm"
    if grep -q '^OCR_HANDWRITING_URL=' "$DIR/config/env"; then
        sed -i '/^OCR_HANDWRITING_URL=/d' "$DIR/config/env"
        restart_service
    fi
    if added "image $LLM_IMAGE"; then docker rmi "$LLM_IMAGE" >/dev/null 2>&1 || true; fi
}

handwriting() {
    need_root
    [ -e "$STATE/before" ] || die "install the service first."
    case ${1:-} in on) ;; off) handwriting_off; say "Handwriting is off and its files are gone."; return ;; *) die "usage: handwriting on|off" ;; esac
    [ -e "$DIR/src/ocr_service/shrink.py" ] || die "update the service first (run the installation again)."
    start_docker
    if ! docker inspect "$LLM" >/dev/null 2>&1; then
        local free mem
        free=$(df -Pm "$DIR" | awk 'NR == 2 {print $4}')
        mem=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
        [ "$free" -ge 5000 ] || [ -s "$DIR/llm/fast-eyes.gguf" ] || die "5 GB of free disk space is needed; there are $free MB."
        [ "$mem" -ge 4500 ] || die "about 4500 MB of free memory is needed; there are $mem MB."
    fi
    step "Downloading the handwriting model (2 GB) and its program (1.3 GB on the disk), once. Some minutes without a message are normal"
    install -d -m 755 "$DIR/llm"
    fast_file "$LLM_MODEL" model
    fast_file "$LLM_EYES" eyes
    pull "$LLM_IMAGE"
    step "Starting it"
    note "container $LLM"
    docker rm -f "$LLM" >/dev/null 2>&1 || true
    # No port to the outside. A small share of the processor: the fast engine goes first.
    docker run -d --name "$LLM" --network "$NET" --restart unless-stopped --read-only --tmpfs /tmp:size=64m \
        --user 10001 --cap-drop ALL --security-opt no-new-privileges --memory 4500m --cpu-shares 128 --pids-limit 256 \
        --log-opt max-size=2m --log-opt max-file=2 -v "$DIR/llm:/models:ro" "$LLM_IMAGE" \
        -m /models/fast-model.gguf --mmproj /models/fast-eyes.gguf -t "$(nproc)" -np 1 -c 4096 --cache-ram 0 --no-ui --offline >/dev/null
    local up=no
    for _ in $(seq 180); do
        docker exec "$LLM" curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1 && { up=yes; break; }
        [ "$(docker inspect -f '{{.State.Restarting}}' "$LLM")" = false ] || break
        sleep 1
    done
    if [ $up = no ]; then docker logs --tail 20 "$LLM" >&2; handwriting_off; die "the model does not start; handwriting stays off."; fi
    if ! grep -q '^OCR_HANDWRITING_URL=' "$DIR/config/env"; then
        printf 'OCR_HANDWRITING_URL=http://%s:8080\n' "$LLM" >> "$DIR/config/env"
    fi
    rm -f "$DIR/llm/model.gguf" "$DIR/llm/eyes.gguf"  # the downloaded form; only the fast one is used
    restart_service
    step "Test (up to a few minutes)"
    docker exec "$NAME" python -m ocr_service.selftest handwriting ||
        { docker logs --tail 20 "$LLM" >&2; handwriting_off; die "the test failed; handwriting is off again."; }
    say "Handwriting is on. To remove it: sudo ocr-service handwriting off"
}

remove_docker() {
    local ours
    ours=$(docker ps -aq | wc -l)
    if [ "$ours" -gt 0 ] || [ "$(docker images -q | wc -l)" -gt 0 ] || [ "$(docker volume ls -q | wc -l)" -gt 0 ]; then
        say "Docker stays: something else on this server uses it now."
        return 1
    fi
    if systemd; then systemctl stop docker.socket docker containerd 2>/dev/null || true; else
        command service docker stop >/dev/null 2>&1 || true
        for _ in $(seq 20); do pgrep -x dockerd >/dev/null || break; sleep 0.5; done
    fi
}

remove_packages() {  # exactly those that came with the installation
    local new
    new=$(comm -13 "$STATE/packages" <(packages))
    [ -n "$new" ] || return 0
    # Never take along something that was installed later and needs one of these.
    local gone extra
    # shellcheck disable=SC2086
    gone=$(apt-get -s purge $new 2>/dev/null | awk '/^Purg/ {print $2}' | sort)
    extra=$(comm -23 <(printf '%s\n' "$gone") <(printf '%s\n' "$new" | sed 's/:.*//' | sort))
    if [ -n "$extra" ]; then say "Packages stay, others need them: ${extra//$'\n'/ }"; return 0; fi
    # shellcheck disable=SC2086
    DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get purge -y -qq $new >/dev/null
}

clean_network() {  # rules and the bridge that a stopped Docker leaves behind
    local t c x
    for c in iptables ip6tables; do
        command -v $c >/dev/null || continue
        for t in filter nat raw; do
            $c -t $t -S 2>/dev/null | grep '^-A' | grep -E -- '-j DOCKER|(-i|-o) (docker0|br-[0-9a-f]{12})' | sed 's/^-A/-D/' |
                while read -r rule; do eval "$c -t $t $rule" 2>/dev/null || true; done
            $c -t $t -S 2>/dev/null | awk '$1 == "-N" && $2 ~ /^DOCKER/ {print $2}' > "$STATE/chains"
            while read -r x; do $c -t $t -F "$x"; done < "$STATE/chains"
            while read -r x; do $c -t $t -X "$x" 2>/dev/null || true; done < "$STATE/chains"
        done
        x=$(awk -v c=$c '$1 == c {print $2}' "$STATE/forward")
        $c -P FORWARD "${x:-ACCEPT}" 2>/dev/null || true
    done
    ip link delete docker0 2>/dev/null || true
    cat "$STATE/ip_forward" > /proc/sys/net/ipv4/ip_forward 2>/dev/null || true
}

uninstall() {
    need_root
    [ -e "$STATE/before" ] || { say "Nothing is installed."; return; }
    # One failing step must not keep the others from being cleaned; the check at the end tells what is left.
    set +e
    trap - ERR
    local docker_too=no
    if added docker; then docker_too=yes; fi
    say "This removes from this server, for good:"
    say "  - the OCR service, its image, keys, usage numbers, certificates and logs ($DIR)"
    [ $docker_too = no ] || say "  - Docker, because this installation brought it (only if nothing else uses it)"
    say "Everything that was here before stays."
    if [ "${1:-}" != --yes ]; then
        local answer=
        read -r -p "Type yes to go on: " answer < /dev/tty || true
        [ "$answer" = yes ] || die "nothing was removed."
    fi
    local kind what purge=no
    if command -v docker >/dev/null; then
        start_docker
        while read -r kind what; do
            [ "$kind" = container ] && docker rm -f "$what" >/dev/null 2>&1 || true
        done < <(cat "$STATE/added" 2>/dev/null)
        while read -r kind what; do
            case $kind in
                network) docker network rm "$what" >/dev/null 2>&1 || true ;;
                image)
                    docker image inspect "$what" >/dev/null 2>&1 || continue
                    if [ -n "$(docker ps -aq --filter "ancestor=$what")" ]; then say "Image $what stays: another container uses it."
                    else docker rmi "$what" >/dev/null 2>&1 || true; fi ;;
            esac
        done < <(cat "$STATE/added" 2>/dev/null)
        # What a failed or interrupted build left behind has no name; the log of our own builds tells which it is.
        if [ -s "$STATE/build.log" ]; then
            sed -n 's/.* ---> Running in \([0-9a-f]\{12\}\).*/\1/p' "$STATE/build.log" | while read -r what; do
                docker rm -f "$what" >/dev/null 2>&1
            done
            sed -n 's/^ ---> \([0-9a-f]\{12\}\).*$/\1/p' "$STATE/build.log" | tac | while read -r what; do
                if [ "$(docker image inspect -f '{{len .RepoTags}}' "$what" 2>/dev/null)" = 0 ]; then docker rmi "$what" >/dev/null 2>&1 || true; fi
            done
        fi
        if [ $docker_too = yes ] && remove_docker; then purge=yes; fi
    fi
    if [ $docker_too = yes ] && ! command -v docker >/dev/null; then purge=yes; fi  # an interrupted cleanup
    if added packages; then
        if [ $docker_too = no ] || [ $purge = yes ] || ! command -v docker >/dev/null; then remove_packages; fi
    fi
    if [ $purge = yes ] && ! command -v dockerd >/dev/null; then
        clean_network
        for what in $DOCKER_DIRS; do
            grep -qxF "$what" "$STATE/dirs" || rm -rf "$what"
        done
        rm -rf /run/docker /run/docker.sock /run/containerd /run/docker.pid
        [ -e "$STATE/docker-group" ] || groupdel docker 2>/dev/null || true
        ! systemd || systemctl daemon-reload
    fi
    if added "file $COMMAND" && [ "$(readlink "$COMMAND")" = "$DIR/ocr-service" ]; then rm -f "$COMMAND"; fi
    rm -rf "$DIR"
    step "Check"
    local left=0
    [ ! -e "$DIR" ] && [ ! -e "$COMMAND" ] || { say "files are left"; left=1; }
    if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
        docker ps -a --format '{{.Names}}' | grep -E "^($NAME|$WEB|$ACME|$LLM)$" && left=1
        docker images --format '{{.Repository}}' | grep -x "$IMAGE" && left=1
        docker network ls --format '{{.Name}}' | grep -x "$NET" && left=1
    fi
    if [ $purge = yes ] && command -v dockerd >/dev/null; then say "Docker is left"; left=1; fi
    [ $left = 0 ] || die "something is left, see above."
    say "Nothing of the OCR service is left on this server."
}

main() {
    local command=${1:-}
    shift || true
    case $command in
        install) install_all "$@" ;;
        uninstall) uninstall "$@" ;;
        status) need_root; status ;;
        keys) need_root; show_keys ;;
        add-key) add_key "$@" ;;
        handwriting) handwriting "$@" ;;
        *) sed -n '2,9p' "$0" 2>/dev/null | sed 's/^# \{0,1\}//'; exit 1 ;;
    esac
}

main "$@"; exit

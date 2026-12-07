#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
socket_dir="$HOME/.local/run/flower-detector"
api_socket="$socket_dir/api.sock"
machine=flower-tailnet

case "${1:-gateway}" in
    api)
        install -d -m 700 "$socket_dir"
        cd "$repo_dir"
        exec python -m uvicorn flower_classifier.detector_server.api:app --uds "$api_socket"
        ;;
    gateway)
        ;;
    *)
        printf 'Usage: %s [api|gateway]\n' "$0" >&2
        exit 2
        ;;
esac

if ! curl -fsS --max-time 10 --unix-socket "$api_socket" \
    http://localhost/model-versions >/dev/null; then
    printf 'Start %s api in a separate lab terminal first.\n' "$0" >&2
    exit 1
fi

export PATH="$PATH:$HOME/.local/bin"
machine_list="$(smolvm machine list --json)"
machine_exists="$(python3 -c '
import json
import sys

machines = json.load(sys.stdin)
print(any(machine["name"] == sys.argv[1] for machine in machines))
' "$machine" <<< "$machine_list")"

if [[ "$machine_exists" == False ]]; then
    smolvm machine create --name "$machine" --net --image alpine:3.23 \
        --mount-socket "$api_socket:/run/flower-api.sock"
fi

if [[ "$machine_exists" == False ]] ||
    ! timeout 10s smolvm machine exec --name "$machine" -- true; then
    smolvm machine start --name "$machine"
fi

# Use a PTY so Tailscale can show its browser login URL immediately.
exec smolvm machine exec -it --name "$machine" -- sh -ec '
    if ! command -v tailscaled >/dev/null ||
       ! command -v socat >/dev/null ||
       ! command -v curl >/dev/null; then
        apk add --no-cache \
            --repository https://dl-cdn.alpinelinux.org/alpine/v3.23/community \
            tailscale socat curl
    fi

    ts() { tailscale --socket=/run/tailscaled.sock "$@"; }

    if ! pidof tailscaled >/dev/null; then
        mkdir -p /var/lib/tailscale
        nohup tailscaled --tun=userspace-networking \
            --state=/var/lib/tailscale/tailscaled.state \
            --socket=/run/tailscaled.sock \
            </dev/null >/tmp/flower-tailscaled.log 2>&1 &
    fi

    attempts=0
    until [ -S /run/tailscaled.sock ]; do
        attempts=$((attempts + 1))
        if [ "$attempts" -ge 15 ]; then
            echo "Tailscale socket did not become ready. Check /tmp/flower-tailscaled.log in the VM." >&2
            exit 1
        fi
        sleep 1
    done
    ts up --hostname=flower-detector-lab --accept-dns=false --timeout=3m

    if ! curl -fsS --max-time 5 http://127.0.0.1:8000/model-versions >/dev/null 2>&1; then
        nohup socat TCP-LISTEN:8000,bind=127.0.0.1,reuseaddr,fork \
            UNIX-CONNECT:/run/flower-api.sock \
            </dev/null >/tmp/flower-socat.log 2>&1 &
        if ! curl -fsS --max-time 5 --retry 3 --retry-connrefused --retry-delay 1 \
            http://127.0.0.1:8000/model-versions; then
            cat /tmp/flower-socat.log >&2
            exit 1
        fi
        printf "\n"
    fi

    ts serve --bg --tcp=8000 tcp://127.0.0.1:8000
    ip="$(ts ip -4)"
    printf "\nOn the Pi, test with:\n  curl -fsS http://%s:8000/model-versions\n" "$ip"
'

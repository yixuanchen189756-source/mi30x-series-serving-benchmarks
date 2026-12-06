#!/usr/bin/env bash
set -euo pipefail

here=$(dirname -- "$(realpath -- "$0")")
state_root=${QWEN_TP2_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/qwen38-mi300x-tp2}
run_dir=$(realpath -m -- "$state_root/gateway")
nginx=${QWEN_NGINX_BIN:-nginx}
config="$here/gateway.conf"
if ! command -v -- "$nginx" >/dev/null; then
    printf 'Install nginx or set QWEN_NGINX_BIN.\n' >&2
    exit 1
fi
mkdir -p -- "$run_dir"

case "${1:-start}" in
    start)
        if [[ -s $run_dir/nginx.pid ]]; then
            printf 'Gateway already has a PID file at %s\n' "$run_dir/nginx.pid" >&2
            exit 1
        fi
        "$nginx" -t -p "$run_dir/" -c "$config"
        exec "$nginx" -p "$run_dir/" -c "$config"
        ;;
    check)
        exec "$nginx" -t -p "$run_dir/" -c "$config"
        ;;
    stop)
        exec "$nginx" -s quit -p "$run_dir/" -c "$config"
        ;;
    *)
        printf 'Usage: %s {start|check|stop}\n' "$0" >&2
        exit 2
        ;;
esac

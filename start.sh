#!/bin/bash
#
# Start Qwen3.5-9B-MLX-4bit serving stack on Apple Silicon
#
# Usage:
#   ./start.sh          # start MLX backend and LiteLLM proxy
#   ./start.sh backend  # start only MLX backend (11112)
#   ./start.sh proxy    # start only LiteLLM proxy (11111)
#
# Architecture:
#   Client -> LiteLLM (11111) -> MLX VLM backend (11112)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Warning: this setup is intended for Apple Silicon macOS with Metal."
fi

# Auto-cleanup any prior run so port-in-use errors don't recur.
# Skip with: SKIP_CLEAN=1 ./start.sh
if [[ "${SKIP_CLEAN:-0}" != "1" && -x "$SCRIPT_DIR/kill.sh" ]]; then
    echo "🧹 Cleaning up any prior serving processes..."
    bash "$SCRIPT_DIR/kill.sh" >/dev/null 2>&1 || true
    sleep 2
fi

# Detect or create venv
if [ -d "venv" ]; then
    VENV_PYTHON="venv/bin/python3"
else
    VENV_PYTHON="python3"
fi

# Entry point commands (available when package is installed via pip/wheel)
# Falls back to relative paths for development (running from source dir)
RUN_SERVER="$($VENV_PYTHON -c "import shutil; print(shutil.which('qwen-server') or '')" 2>/dev/null)"
RUN_PROXY="$($VENV_PYTHON -c "import shutil; print(shutil.which('qwen-litellm') or shutil.which('qwen-compress') or '')" 2>/dev/null)"
# Fall back to relative paths (development mode)
RUN_SERVER="${RUN_SERVER:-$SCRIPT_DIR/qwen35_mlx_server.py}"
RUN_PROXY="${RUN_PROXY:-$SCRIPT_DIR/server_compress.py}"

mkdir -p logs
SERVICE_FAILURE=0

check_started() {
    local pid="$1"
    local name="$2"
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "⚠️  $name exited immediately. Check logs/ or run from a normal Terminal session."
        SERVICE_FAILURE=1
    fi
}

wait_backend_health() {
    local pid="$1"
    local host="${QWEN_MLX_HOST:-127.0.0.1}"
    local port="${QWEN_MLX_PORT:-11112}"
    local deadline="${QWEN_MLX_STARTUP_TIMEOUT:-300}"

    if [[ "$host" == "0.0.0.0" ]]; then
        host="127.0.0.1"
    fi

    echo "Waiting for backend health on http://$host:$port/health..."
    for _ in $(seq 1 "$deadline"); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "⚠️  MLX backend exited before it became healthy."
            tail -n 40 "$SCRIPT_DIR/logs/qwen35_mlx_server.log" 2>/dev/null || true
            SERVICE_FAILURE=1
            return 1
        fi
        if curl -fsS "http://$host:$port/health" >/dev/null 2>&1; then
            echo "✅ MLX backend is healthy."
            return 0
        fi
        sleep 1
    done

    echo "⚠️  MLX backend did not become healthy within ${deadline}s."
    tail -n 40 "$SCRIPT_DIR/logs/qwen35_mlx_server.log" 2>/dev/null || true
    SERVICE_FAILURE=1
    return 1
}

wait_proxy_health() {
    local pid="$1"
    local host="${LITE_LLM_PROXY_HOST:-127.0.0.1}"
    local port="${LITE_LLM_PROXY_PORT:-11111}"
    local deadline="${LITE_LLM_PROXY_STARTUP_TIMEOUT:-60}"

    if [[ "$host" == "0.0.0.0" ]]; then
        host="127.0.0.1"
    fi

    echo "Waiting for LiteLLM proxy liveness on http://$host:$port/health/liveliness..."
    for _ in $(seq 1 "$deadline"); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "⚠️  LiteLLM proxy exited before it became healthy."
            tail -n 80 "$SCRIPT_DIR/logs/litellm_proxy.log" 2>/dev/null || true
            SERVICE_FAILURE=1
            return 1
        fi
        if curl -fsS "http://$host:$port/health/liveliness" >/dev/null 2>&1; then
            echo "✅ LiteLLM proxy is live."
            return 0
        fi
        sleep 1
    done

    echo "⚠️  LiteLLM proxy did not become live within ${deadline}s."
    tail -n 80 "$SCRIPT_DIR/logs/litellm_proxy.log" 2>/dev/null || true
    SERVICE_FAILURE=1
    return 1
}

start_backend() {
    echo "🚀 Starting MLX VLM backend (port 11112)..."
    echo "Model: ${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
    echo "Loading model weights during backend startup; progress is printed below and in logs/qwen35_mlx_server.log"
    if [[ -x "$RUN_SERVER" ]] && [[ ! "$RUN_SERVER" == *.py ]]; then
        $RUN_SERVER &
    else
        $VENV_PYTHON "$RUN_SERVER" &
    fi
    local pid=$!
    echo "Backend PID: $pid"
    check_started "$pid" "MLX backend"
    BACKEND_PID="$pid"
}

start_proxy() {
    echo "🚀 Starting LiteLLM proxy (port 11111)..."
    if [[ -x "$RUN_PROXY" ]] && [[ ! "$RUN_PROXY" == *.py ]]; then
        $RUN_PROXY &
    else
        $VENV_PYTHON "$RUN_PROXY" &
    fi
    local pid=$!
    echo "Proxy PID: $pid"
    check_started "$pid" "LiteLLM proxy"
    PROXY_PID="$pid"
}

case "${1:-both}" in
    both)
        start_backend
        wait_backend_health "$BACKEND_PID" || exit 1
        start_proxy
        wait_proxy_health "$PROXY_PID" || exit 1
        echo ""
        echo "✅ All services started:"
        echo "   MLX backend:    http://${QWEN_MLX_HOST:-127.0.0.1}:11112"
        echo "   LiteLLM proxy:  http://${LITE_LLM_PROXY_HOST:-127.0.0.1}:11111"
        echo ""
        echo "Test with:"
        echo "  curl http://127.0.0.1:11112/health"
        echo "  curl http://127.0.0.1:11112/status"
        echo "  curl http://127.0.0.1:11111/health/liveliness"
        if [[ "$SERVICE_FAILURE" -eq 1 ]]; then
            echo ""
            echo "⚠️  One or more services exited during startup."
        fi
        ;;
    backend)
        start_backend
        wait_backend_health "$BACKEND_PID" || exit 1
        ;;
    proxy)
        start_proxy
        wait_proxy_health "$PROXY_PID" || exit 1
        ;;
    *)
        echo "Usage: $0 [both|backend|proxy]"
        exit 1
        ;;
esac

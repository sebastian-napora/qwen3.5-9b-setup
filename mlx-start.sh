#!/usr/bin/env bash
#
# Start the Apple Silicon MLX + LiteLLM stack with speculative decoding only.
#
# Usage:
#   ./mlx-start.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

usage() {
    cat <<'EOF'
Start the Apple Silicon MLX + LiteLLM stack with speculative decoding only.

Usage:
  ./mlx-start.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -gt 0 ]]; then
    echo "This runtime bundle starts speculative decoding only and accepts no mode arguments." >&2
    usage >&2
    exit 1
fi

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Warning: this setup is intended for Apple Silicon macOS with Metal."
fi

VENV_DIR="$SCRIPT_DIR/venv"
QWEN_SERVER="$VENV_DIR/bin/qwen-server"
QWEN_LITELLM="$VENV_DIR/bin/qwen-litellm"

if [[ ! -x "$QWEN_SERVER" || ! -x "$QWEN_LITELLM" ]]; then
    cat >&2 <<'EOF'
Missing runtime commands in ./venv.

Run these first:
  ./setup_mlx_venv.sh
  ./install_mlx_package.sh
EOF
    exit 1
fi

mkdir -p "$SCRIPT_DIR/logs"

export QWEN_MLX_APP_DIR="$SCRIPT_DIR"
export QWEN_MLX_LOG_DIR="$SCRIPT_DIR/logs"
export LITE_LLM_CONFIG_PATH="$SCRIPT_DIR/lite_llm_config.yaml"

export QWEN_MLX_HOST="${QWEN_MLX_HOST:-127.0.0.1}"
export QWEN_MLX_PORT="${QWEN_MLX_PORT:-11112}"
export LITE_LLM_PROXY_HOST="${LITE_LLM_PROXY_HOST:-127.0.0.1}"
export LITE_LLM_PROXY_PORT="${LITE_LLM_PROXY_PORT:-11111}"

export QWEN_MLX_MODEL="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
export QWEN_MLX_DRAFT_MODEL="${QWEN_MLX_DRAFT_MODEL:-z-lab/Qwen3.5-9B-DFlash}"
export QWEN_MLX_DRAFT_KIND="${QWEN_MLX_DRAFT_KIND:-dflash}"

if [[ "${SKIP_CLEAN:-0}" != "1" && -x "$SCRIPT_DIR/kill.sh" ]]; then
    echo "Cleaning up any previous MLX serving processes..."
    bash "$SCRIPT_DIR/kill.sh" >/dev/null 2>&1 || true
    sleep 2
fi

wait_http() {
    local pid="$1"
    local url="$2"
    local name="$3"
    local log_file="$4"
    local deadline="$5"

    echo "Waiting for $name: $url"
    for _ in $(seq 1 "$deadline"); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "$name exited before it became healthy." >&2
            tail -n 80 "$log_file" 2>/dev/null || true
            return 1
        fi
        if curl -fsS "$url" >/dev/null 2>&1; then
            echo "$name is healthy."
            return 0
        fi
        sleep 1
    done

    echo "$name did not become healthy within ${deadline}s." >&2
    tail -n 80 "$log_file" 2>/dev/null || true
    return 1
}

echo "Starting speculative MLX stack:"
echo "  Target model: $QWEN_MLX_MODEL"
echo "  Draft model:  $QWEN_MLX_DRAFT_MODEL"
echo "  Draft kind:   $QWEN_MLX_DRAFT_KIND"
echo "  Backend:      http://$QWEN_MLX_HOST:$QWEN_MLX_PORT"
echo "  Proxy:        http://$LITE_LLM_PROXY_HOST:$LITE_LLM_PROXY_PORT"
echo ""

"$QWEN_SERVER" > "$SCRIPT_DIR/logs/qwen35_mlx_server.log" 2>&1 &
BACKEND_PID=$!
echo "Backend PID: $BACKEND_PID"

wait_http \
    "$BACKEND_PID" \
    "http://${QWEN_MLX_HOST}:${QWEN_MLX_PORT}/health" \
    "MLX backend" \
    "$SCRIPT_DIR/logs/qwen35_mlx_server.log" \
    "${QWEN_MLX_STARTUP_TIMEOUT:-300}"

"$QWEN_LITELLM" > "$SCRIPT_DIR/logs/litellm_proxy.log" 2>&1 &
PROXY_PID=$!
echo "Proxy PID: $PROXY_PID"

wait_http \
    "$PROXY_PID" \
    "http://${LITE_LLM_PROXY_HOST}:${LITE_LLM_PROXY_PORT}/health/liveliness" \
    "LiteLLM proxy" \
    "$SCRIPT_DIR/logs/litellm_proxy.log" \
    "${LITE_LLM_PROXY_STARTUP_TIMEOUT:-60}"

cat <<EOF

Speculative MLX server is running.

Health:
  curl http://127.0.0.1:11112/health
  curl http://127.0.0.1:11111/health/liveliness

Stop:
  ./kill.sh
EOF

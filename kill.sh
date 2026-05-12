#!/usr/bin/env bash
#
# Stop the local Qwen3.5 MLX backend and LiteLLM proxy.
#
set -euo pipefail

for pattern in \
    "qwen35_mlx_server.py" \
    "qwen-server" \
    "server_compress.py" \
    "qwen-litellm" \
    "qwen-compress"; do
    pkill -f "$pattern" 2>/dev/null || true
done

for port in 11111 11112 11113; do
    if command -v lsof >/dev/null 2>&1; then
        while IFS= read -r pid; do
            [[ -z "$pid" ]] && continue
            kill -9 "$pid" 2>/dev/null || true
            echo "Killed PID $pid on port $port"
        done < <(lsof -ti tcp:"$port" 2>/dev/null || true)
    fi
done

echo "Qwen3.5 MLX serving processes stopped"
if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:11111 -iTCP:11112 -iTCP:11113 -sTCP:LISTEN 2>/dev/null || echo "  ports are free"
fi

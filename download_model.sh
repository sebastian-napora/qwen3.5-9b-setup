#!/usr/bin/env bash
#
# Pre-download the Qwen3.5 MLX model into the Hugging Face cache.
#
# Usage:
#   ./download_model.sh
#   ./download_model.sh --model mlx-community/Qwen3.5-9B-MLX-4bit
#   ./download_model.sh --cache-dir /path/to/hf-cache
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_ID="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
CACHE_DIR=""
REVISION=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL_ID="$2"
            shift 2
            ;;
        --cache-dir)
            CACHE_DIR="$2"
            shift 2
            ;;
        --revision)
            REVISION="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Warning: this model is intended for Apple Silicon macOS with Metal."
fi

if [[ -x "$SCRIPT_DIR/venv/bin/hf" ]]; then
    HF_CMD=("$SCRIPT_DIR/venv/bin/hf")
elif command -v hf >/dev/null 2>&1; then
    HF_CMD=("hf")
elif [[ -x "$SCRIPT_DIR/venv/bin/huggingface-cli" ]]; then
    HF_CMD=("$SCRIPT_DIR/venv/bin/huggingface-cli")
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD=("huggingface-cli")
else
    cat >&2 <<'EOF'
Could not find the Hugging Face CLI.

Run ./install.sh first, then try again.
EOF
    exit 1
fi

DOWNLOAD_CMD=("${HF_CMD[@]}" download "$MODEL_ID")
if [[ -n "$REVISION" ]]; then
    DOWNLOAD_CMD+=(--revision "$REVISION")
fi
if [[ -n "$CACHE_DIR" ]]; then
    DOWNLOAD_CMD+=(--cache-dir "$CACHE_DIR")
fi

echo "Downloading model:"
echo "  model: $MODEL_ID"
if [[ -n "$CACHE_DIR" ]]; then
    echo "  cache: $CACHE_DIR"
else
    echo "  cache: default Hugging Face cache"
fi
echo ""

DOWNLOAD_PATH="$("${DOWNLOAD_CMD[@]}")"
DOWNLOAD_PATH="${DOWNLOAD_PATH#path=}"

echo ""
echo "Model is available at:"
echo "  $DOWNLOAD_PATH"
du -shL "$DOWNLOAD_PATH" 2>/dev/null || du -sh "$DOWNLOAD_PATH" 2>/dev/null || true

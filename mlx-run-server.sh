#!/usr/bin/env bash
#
# Run the local MLX serving stack in direct or speculative mode.
#
# Usage:
#   ./mlx-run-server.sh
#   ./mlx-run-server.sh --mode direct
#   ./mlx-run-server.sh --mode speculative
#   ./mlx-run-server.sh --mode speculative --target-model mlx-community/Qwen3.5-9B-MLX-4bit --draft-model z-lab/Qwen3.5-9B-DFlash
#   ./mlx-run-server.sh --service backend
#   ./mlx-run-server.sh --service proxy
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="direct"
SERVICE="both"
TARGET_MODEL=""
DRAFT_MODEL=""
DRAFT_KIND="dflash"
DRAFT_BLOCK_SIZE=""

usage() {
    cat <<'EOF'
Run the local MLX serving stack in direct or speculative mode.

Usage:
  ./mlx-run-server.sh
  ./mlx-run-server.sh --mode direct
  ./mlx-run-server.sh --mode speculative
  ./mlx-run-server.sh --mode speculative --target-model mlx-community/Qwen3.5-9B-MLX-4bit --draft-model z-lab/Qwen3.5-9B-DFlash
  ./mlx-run-server.sh --service backend
  ./mlx-run-server.sh --service proxy
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --service)
            SERVICE="$2"
            shift 2
            ;;
        --target-model)
            TARGET_MODEL="$2"
            shift 2
            ;;
        --draft-model)
            DRAFT_MODEL="$2"
            shift 2
            ;;
        --draft-kind)
            DRAFT_KIND="$2"
            shift 2
            ;;
        --draft-block-size)
            DRAFT_BLOCK_SIZE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

case "$MODE" in
    direct|speculative) ;;
    *)
        echo "Unknown mode: $MODE" >&2
        usage >&2
        exit 1
        ;;
esac

case "$SERVICE" in
    both|backend|proxy) ;;
    *)
        echo "Unknown service: $SERVICE" >&2
        usage >&2
        exit 1
        ;;
esac

if [[ -n "$TARGET_MODEL" ]]; then
    export QWEN_MLX_MODEL="$TARGET_MODEL"
fi

if [[ "$MODE" == "speculative" ]]; then
    export QWEN_MLX_MODEL="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
    export QWEN_MLX_DRAFT_MODEL="${DRAFT_MODEL:-${QWEN_MLX_DRAFT_MODEL:-z-lab/Qwen3.5-9B-DFlash}}"
    export QWEN_MLX_DRAFT_KIND="${QWEN_MLX_DRAFT_KIND:-$DRAFT_KIND}"
    if [[ -n "$DRAFT_BLOCK_SIZE" ]]; then
        export QWEN_MLX_DRAFT_BLOCK_SIZE="$DRAFT_BLOCK_SIZE"
    fi

    echo "Starting speculative MLX stack:"
    echo "  Target model: ${QWEN_MLX_MODEL}"
    echo "  Draft model:  ${QWEN_MLX_DRAFT_MODEL}"
    echo "  Draft kind:   ${QWEN_MLX_DRAFT_KIND}"
    if [[ -n "${QWEN_MLX_DRAFT_BLOCK_SIZE:-}" ]]; then
        echo "  Draft block:  ${QWEN_MLX_DRAFT_BLOCK_SIZE}"
    fi
else
    unset QWEN_MLX_DRAFT_MODEL
    unset QWEN_MLX_DRAFT_KIND
    unset QWEN_MLX_DRAFT_BLOCK_SIZE
    export QWEN_MLX_MODEL="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"

    echo "Starting direct MLX stack:"
    echo "  Target model: ${QWEN_MLX_MODEL}"
fi
echo ""

exec "$SCRIPT_DIR/mlx-start.sh" "$SERVICE"

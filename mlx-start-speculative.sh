#!/usr/bin/env bash
#
# Start the Apple Silicon MLX + LiteLLM stack with DFlash speculative decoding.
#
# Usage:
#   ./mlx-start-speculative.sh          # start backend + proxy with 9B target + 9B DFlash drafter
#   ./mlx-start-speculative.sh backend  # start only MLX backend with speculative decoding
#   ./mlx-start-speculative.sh proxy    # start only LiteLLM proxy
#   ./mlx-start-speculative.sh both     # start backend + proxy
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

usage() {
    cat <<'EOF'
Start the Apple Silicon MLX + LiteLLM stack with DFlash speculative decoding.

Usage:
  ./mlx-start-speculative.sh          # start backend + proxy with 9B target + 9B DFlash drafter
  ./mlx-start-speculative.sh backend  # start only MLX backend with speculative decoding
  ./mlx-start-speculative.sh proxy    # start only LiteLLM proxy
  ./mlx-start-speculative.sh both     # start backend + proxy
EOF
}

MODE="${1:-both}"
case "$MODE" in
    -h|--help)
        usage
        exit 0
        ;;
    both|backend|proxy)
        ;;
    *)
        echo "Unknown mode: $MODE" >&2
        usage >&2
        exit 1
        ;;
esac

# Keep the 9B model as the target/verifier, and use the matching 9B DFlash
# drafter for speculative decoding. Override these env vars before launching
# if you intentionally want a different matched target/draft pair.
export QWEN_MLX_MODEL="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
export QWEN_MLX_DRAFT_MODEL="${QWEN_MLX_DRAFT_MODEL:-z-lab/Qwen3.5-9B-DFlash}"
export QWEN_MLX_DRAFT_KIND="${QWEN_MLX_DRAFT_KIND:-dflash}"

echo "Speculative decoding defaults:"
echo "  Target model: $QWEN_MLX_MODEL"
echo "  Draft model:  $QWEN_MLX_DRAFT_MODEL"
echo "  Draft kind:   $QWEN_MLX_DRAFT_KIND"
echo ""

exec "$SCRIPT_DIR/mlx-start.sh" "$MODE"

#!/usr/bin/env bash
#
# Prepare the local Apple Silicon MLX environment for this Qwen3.5 stack.
#
# Usage:
#   ./setup_mlx_env.sh
#   ./setup_mlx_env.sh --download-models
#   ./setup_mlx_env.sh --speculative
#   ./setup_mlx_env.sh --download-models --speculative
#   ./setup_mlx_env.sh --recreate --python python3.12
#
# What it does:
#   1. Checks Apple Silicon macOS and Python >= 3.12.
#   2. Creates/reuses ./venv.
#   3. Installs this project with runtime dependencies.
#   4. Verifies key imports and console scripts.
#   5. Optionally predownloads the target model and matching DFlash drafter.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN=""
RECREATE=0
DOWNLOAD_MODELS=0
SPECULATIVE=0
TARGET_MODEL="${QWEN_MLX_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
DRAFT_MODEL="${QWEN_MLX_DRAFT_MODEL:-z-lab/Qwen3.5-9B-DFlash}"

usage() {
    cat <<'EOF'
Prepare the local Apple Silicon MLX environment for this Qwen3.5 stack.

Usage:
  ./setup_mlx_env.sh
  ./setup_mlx_env.sh --download-models
  ./setup_mlx_env.sh --speculative
  ./setup_mlx_env.sh --download-models --speculative
  ./setup_mlx_env.sh --recreate --python python3.12

What it does:
  1. Checks Apple Silicon macOS and Python >= 3.12.
  2. Creates/reuses ./venv.
  3. Installs this project with runtime dependencies.
  4. Verifies key imports and console scripts.
  5. Optionally predownloads the target model and matching DFlash drafter.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --recreate)
            RECREATE=1
            shift
            ;;
        --download-models)
            DOWNLOAD_MODELS=1
            shift
            ;;
        --speculative)
            SPECULATIVE=1
            shift
            ;;
        --target-model)
            TARGET_MODEL="$2"
            shift 2
            ;;
        --draft-model)
            DRAFT_MODEL="$2"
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

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "⚠️  This setup is tuned for Apple Silicon macOS with Metal."
    echo "   Continuing anyway, but MLX GPU inference may not work here."
fi

if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3.14 python3.13 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "❌ No python3 interpreter found. Try: ./setup_mlx_env.sh --python /path/to/python3" >&2
    exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "🐍 Python: $PYTHON_BIN ($PY_VER)"

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    echo "❌ Python >= 3.12 is required." >&2
    exit 1
fi

VENV_DIR="$SCRIPT_DIR/venv"
if [[ "$RECREATE" -eq 1 && -d "$VENV_DIR" ]]; then
    echo "🧹 Recreating venv: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "📦 Creating venv: $VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "📦 Reusing venv: $VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "⬆️  Upgrading packaging tools"
python -m pip install --upgrade pip setuptools wheel

echo "📥 Installing project runtime dependencies"
python -m pip install -e ".[runtime]"

echo "🔎 Verifying key Python packages"
python - <<'PY'
import importlib.util
import sys

mods = ["fastapi", "uvicorn", "litellm", "huggingface_hub", "mlx", "mlx_vlm"]
missing = []
for mod in mods:
    if importlib.util.find_spec(mod) is None:
        print(f"   ❌ {mod}")
        missing.append(mod)
    else:
        print(f"   ✅ {mod}")

sys.exit(1 if missing else 0)
PY

echo "🔎 Verifying local console scripts"
for cmd in qwen-server qwen-litellm qwen-compress; do
    if command -v "$cmd" >/dev/null 2>&1; then
        echo "   ✅ $cmd -> $(command -v "$cmd")"
    else
        echo "   ⚠️  $cmd not found on PATH"
    fi
done

if [[ "$DOWNLOAD_MODELS" -eq 1 ]]; then
    echo "📦 Pre-downloading target model"
    "$SCRIPT_DIR/download_model.sh" --model "$TARGET_MODEL"

    if [[ "$SPECULATIVE" -eq 1 ]]; then
        echo "📦 Pre-downloading speculative draft model"
        "$SCRIPT_DIR/download_model.sh" --model "$DRAFT_MODEL"
    fi
fi

cat <<EOF

✅ MLX environment setup complete.

Target model:
  $TARGET_MODEL

Speculative draft model:
  $DRAFT_MODEL

Start normal stack:
  ./mlx-start.sh

Start speculative stack:
  ./mlx-start-speculative.sh

Useful checks:
  curl http://127.0.0.1:11112/health
  curl http://127.0.0.1:11111/health/liveliness
EOF

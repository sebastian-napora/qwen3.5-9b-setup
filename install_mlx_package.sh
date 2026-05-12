#!/usr/bin/env bash
#
# Install a built qwen35-mlx-setup wheel from the local dist bundle.
#
# Usage:
#   ./install_mlx_package.sh
#   ./install_mlx_package.sh --recreate
#   ./install_mlx_package.sh --python python3.12
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN=""
RECREATE=0
VENV_DIR="$SCRIPT_DIR/venv"

usage() {
    cat <<'EOF'
Install a built qwen35-mlx-setup wheel from the local dist bundle.

Usage:
  ./install_mlx_package.sh
  ./install_mlx_package.sh --recreate
  ./install_mlx_package.sh --python python3.12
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

if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3.12 python3.13 python3.14 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "❌ No python3 interpreter found. Use --python /path/to/python3" >&2
    exit 1
fi

WHEEL=""
for wheel_dir in "$SCRIPT_DIR/wheels" "$SCRIPT_DIR"; do
    if [[ -d "$wheel_dir" ]]; then
        WHEEL="$(find "$wheel_dir" -maxdepth 1 -name 'qwen35_mlx_setup-*.whl' | sort | tail -n 1)"
        if [[ -n "$WHEEL" ]]; then
            break
        fi
    fi
done

if [[ -z "$WHEEL" ]]; then
    echo "❌ No wheel found. Checked:" >&2
    echo "   $SCRIPT_DIR/wheels" >&2
    echo "   $SCRIPT_DIR" >&2
    exit 1
fi

if [[ "$RECREATE" -eq 1 && -d "$VENV_DIR" ]]; then
    echo "🧹 Removing existing venv at $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "📦 Creating venv at $VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "📦 Reusing venv at $VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]] || ! "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "❌ Venv is missing Python or pip: $VENV_DIR" >&2
    echo "Run: ./setup_mlx_venv.sh --recreate" >&2
    exit 1
fi

VENV_PYTHON="$VENV_DIR/bin/python"
PIP_FLAGS=(--disable-pip-version-check --progress-bar off)

echo "📥 Installing wheel with runtime dependencies"
"$VENV_PYTHON" -m pip install "${PIP_FLAGS[@]}" "${WHEEL}[runtime]"

cat <<EOF

✅ Package installed.

Start speculative MLX server:
  ./mlx-start.sh

Stop server:
  ./kill.sh
EOF

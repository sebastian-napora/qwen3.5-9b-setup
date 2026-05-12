#!/usr/bin/env bash
#
# Create or refresh the local Python virtual environment for the MLX bundle.
#
# Usage:
#   ./setup_mlx_venv.sh
#   ./setup_mlx_venv.sh --recreate
#   ./setup_mlx_venv.sh --python python3.12
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN=""
RECREATE=0
VENV_DIR="$SCRIPT_DIR/venv"

usage() {
    cat <<'EOF'
Create or refresh the local Python virtual environment for the MLX bundle.

Usage:
  ./setup_mlx_venv.sh
  ./setup_mlx_venv.sh --recreate
  ./setup_mlx_venv.sh --python python3.12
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

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Warning: this setup is intended for Apple Silicon macOS with Metal."
fi

if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3.12 python3.13 python3.14 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "No python3 interpreter found. Use --python /path/to/python3" >&2
    exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Using Python: $PYTHON_BIN ($PY_VER)"

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    echo "Python >= 3.12 is required." >&2
    exit 1
fi

venv_has_pip() {
    [[ -x "$VENV_DIR/bin/python" ]] && "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1
}

if [[ "$RECREATE" -eq 1 && -d "$VENV_DIR" ]]; then
    echo "Removing existing venv: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if [[ -d "$VENV_DIR" ]] && ! venv_has_pip; then
    echo "Found incomplete venv without pip: $VENV_DIR"
    echo "Removing it so setup can create a clean venv."
    rm -rf "$VENV_DIR"
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating venv: $VENV_DIR"
    echo "This can take a minute while Python bootstraps pip."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "Reusing venv: $VENV_DIR"
fi

if ! venv_has_pip; then
    echo "Venv was created, but pip is not available." >&2
    echo "Try again with: ./setup_mlx_venv.sh --recreate" >&2
    exit 1
fi

cat <<EOF

MLX venv is ready.

Next:
  ./install_mlx_package.sh
EOF

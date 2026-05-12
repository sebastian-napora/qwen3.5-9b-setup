#!/usr/bin/env bash
#
# Build the speculative-only MLX runtime package for MacBook / Apple Silicon.
#
# Usage:
#   ./build_mlx_package.sh
#   ./build_mlx_package.sh --clean
#   ./build_mlx_package.sh --skip-verify
#
# Output:
#   dist/
#     RUN_README.md
#     setup_mlx_venv.sh
#     install_mlx_package.sh
#     mlx-start.sh
#     kill.sh
#     lite_llm_config.yaml
#     wheels/*.whl
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CLEAN=0
VERIFY=1
DIST_DIR="$SCRIPT_DIR/dist"
WHEELS_DIR="$DIST_DIR/wheels"
BUILD_WHEEL_DIR="$SCRIPT_DIR/build/package-wheels"

usage() {
    cat <<'EOF'
Build the speculative-only MLX runtime package for MacBook / Apple Silicon.

Usage:
  ./build_mlx_package.sh
  ./build_mlx_package.sh --clean
  ./build_mlx_package.sh --skip-verify

Output:
  dist/
    RUN_README.md
    setup_mlx_venv.sh
    install_mlx_package.sh
    mlx-start.sh
    kill.sh
    lite_llm_config.yaml
    wheels/*.whl
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)
            CLEAN=1
            shift
            ;;
        --skip-verify)
            VERIFY=0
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

if [[ -x "$SCRIPT_DIR/venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/venv/bin/python"
else
    PYTHON="python3"
fi

if [[ "$CLEAN" -eq 1 ]]; then
    echo "Cleaning build artifacts"
    rm -rf "$SCRIPT_DIR/build" "$SCRIPT_DIR/dist" "$SCRIPT_DIR"/*.egg-info
fi

if [[ "$VERIFY" -eq 1 ]]; then
    echo "Syntax checks"
    "$PYTHON" -m py_compile qwen35_mlx_server.py server_compress.py qwen_mlx_memory.py
    bash -n setup_mlx_venv.sh
    bash -n install_mlx_package.sh
    bash -n mlx-start.sh
    bash -n kill.sh
fi

if ! "$PYTHON" -c 'import build' >/dev/null 2>&1; then
    echo "Installing Python build backend"
    "$PYTHON" -m pip install --upgrade build
fi

echo "Building wheel"
rm -rf "$BUILD_WHEEL_DIR"
mkdir -p "$BUILD_WHEEL_DIR"
"$PYTHON" -m build --wheel --no-isolation --outdir "$BUILD_WHEEL_DIR"

echo "Creating runtime dist: $DIST_DIR"
rm -rf "$DIST_DIR"
mkdir -p "$WHEELS_DIR"

cp "$BUILD_WHEEL_DIR"/*.whl "$WHEELS_DIR/"
cp setup_mlx_venv.sh "$DIST_DIR/"
cp install_mlx_package.sh "$DIST_DIR/"
cp mlx-start.sh "$DIST_DIR/"
cp kill.sh "$DIST_DIR/"
cp lite_llm_config.yaml "$DIST_DIR/"

chmod +x \
    "$DIST_DIR/setup_mlx_venv.sh" \
    "$DIST_DIR/install_mlx_package.sh" \
    "$DIST_DIR/mlx-start.sh" \
    "$DIST_DIR/kill.sh"

cat > "$DIST_DIR/RUN_README.md" <<'EOF'
# Qwen3.5 MLX Speculative Runtime

This directory contains the files needed to run the local MLX server on Apple
Silicon macOS. The runtime starts speculative decoding only.

## 1. Set up the environment

```bash
./setup_mlx_venv.sh
```

This creates `./venv` with Python 3.12 or newer and verifies that `pip` is
available. It does not install runtime packages yet.

To rebuild the venv from scratch:

```bash
./setup_mlx_venv.sh --recreate
```

If setup was interrupted with `Ctrl+C`, just run `./setup_mlx_venv.sh` again.
The script removes an incomplete `./venv` automatically when `pip` is missing.

## 2. Install the package and runtime dependencies

```bash
./install_mlx_package.sh
```

This installs the wheel from `./wheels` into `./venv` with the MLX, FastAPI,
Uvicorn, LiteLLM, and Hugging Face runtime dependencies. This is the step that
downloads Python packages.

## 3. Run the server

```bash
./mlx-start.sh
```

This starts:

- MLX backend: `http://127.0.0.1:11112`
- LiteLLM OpenAI-compatible proxy: `http://127.0.0.1:11111`

Speculative decoding defaults:

- Target model: `mlx-community/Qwen3.5-9B-MLX-4bit`
- Draft model: `z-lab/Qwen3.5-9B-DFlash`
- Draft kind: `dflash`

The first run may download model weights into the Hugging Face cache and can
take a while.

## 4. Check the server

```bash
curl http://127.0.0.1:11112/health
curl http://127.0.0.1:11111/health/liveliness
```

Small chat test:

```bash
curl http://127.0.0.1:11111/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b-mlx-4bit",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 80
  }'
```

## 5. Stop the server

```bash
./kill.sh
```

This stops the local MLX backend, LiteLLM proxy, and frees ports `11111`,
`11112`, and `11113`.

## Included files

| File | Purpose |
| --- | --- |
| `setup_mlx_venv.sh` | Creates or refreshes the local Python venv. |
| `install_mlx_package.sh` | Installs the wheel and runtime packages into the venv. |
| `mlx-start.sh` | Starts the speculative-only MLX backend and LiteLLM proxy. |
| `kill.sh` | Stops the server processes and frees local ports. |
| `lite_llm_config.yaml` | LiteLLM routing config for the local MLX backend. |
| `wheels/*.whl` | The built Python package used by the installer. |

Run these commands from this directory in a normal macOS Terminal session.
EOF

echo ""
echo "Build complete."
echo "Runtime dist:"
echo "  $DIST_DIR"
echo ""
echo "Files:"
find "$DIST_DIR" -maxdepth 2 -type f -print | sort

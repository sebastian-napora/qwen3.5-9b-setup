# Qwen3.5-9B-MLX-4bit MacBook Setup

Simple local Apple Silicon serving stack:

```text
Client -> LiteLLM proxy (127.0.0.1:11111) -> MLX VLM backend (127.0.0.1:11112)
```

The target model is a 4-bit MLX VLM conversion of `Qwen/Qwen3.5-9B`, so this
project uses `mlx-vlm` for the backend and LiteLLM for the OpenAI-compatible
proxy.

## Quick Start

```bash
cd /Users/sna/Desktop/projects/qwen3.5-9b-mlx-4bit-setup
./install.sh
./download_model.sh
./start.sh
```

Health checks:

```bash
curl http://127.0.0.1:11112/health
curl http://127.0.0.1:11111/
```

Stop everything:

```bash
./kill.sh
```

Run `./start.sh` from a normal Terminal session. Headless or sandboxed sessions
can block localhost socket binding or Metal GPU access.

## Scripts

| Script | Purpose |
|---|---|
| `install.sh` | Creates/reuses `./venv` and installs the MLX backend plus LiteLLM proxy. |
| `download_model.sh` | Pre-downloads `mlx-community/Qwen3.5-9B-MLX-4bit` into the Hugging Face cache. |
| `start.sh` | Starts backend + LiteLLM proxy by default. Also accepts `backend` or `proxy`. |
| `mlx-start.sh` | Compatibility wrapper around `start.sh`. |
| `kill.sh` | Stops stack processes and frees ports `11111`, `11112`, and `11113`. |

## Models

Backend model:

```text
mlx-community/Qwen3.5-9B-MLX-4bit
```

LiteLLM aliases:

```text
qwen3.5-9b-mlx-4bit
qwen35mlx
```

## Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/v1/chat/completions` | POST | OpenAI-compatible chat API. |
| `/v1/models` | GET | Model list for OpenAI-compatible clients. |
| `/health` | GET | Backend health check. |
| `/v1/chat/image` | POST | Backend image-analysis convenience endpoint. |

## Smoke Test

```bash
curl http://127.0.0.1:11111/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b-mlx-4bit",
    "messages": [{"role": "user", "content": "Say hello from MLX in one short sentence."}],
    "max_tokens": 80
  }'
```

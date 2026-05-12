#!/usr/bin/env python3
"""OpenAI-compatible MLX VLM server for Qwen3.5-9B-MLX-4bit on Apple Silicon."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from qwen_mlx_memory import apply_mlx_memory_limit

MODEL_ID = os.environ.get("QWEN_MLX_MODEL", "mlx-community/Qwen3.5-9B-MLX-4bit")
HOST = os.environ.get("QWEN_MLX_HOST", "127.0.0.1")
PORT = int(os.environ.get("QWEN_MLX_PORT", "11112"))
DEFAULT_MAX_TOKENS = int(os.environ.get("QWEN_MLX_MAX_TOKENS", "4096"))
DEFAULT_TEMPERATURE = float(os.environ.get("QWEN_MLX_TEMPERATURE", "0.7"))
DEFAULT_TOP_P = float(os.environ.get("QWEN_MLX_TOP_P", "0.8"))
DEFAULT_DRAFT_MODEL = os.environ.get("QWEN_MLX_DRAFT_MODEL") or os.environ.get(
    "MLX_VLM_DRAFT_MODEL"
)
DEFAULT_DRAFT_KIND = os.environ.get("QWEN_MLX_DRAFT_KIND") or os.environ.get(
    "MLX_VLM_DRAFT_KIND"
)
DEFAULT_DRAFT_BLOCK_SIZE = os.environ.get("QWEN_MLX_DRAFT_BLOCK_SIZE") or os.environ.get(
    "MLX_VLM_DRAFT_BLOCK_SIZE"
)
TOOL_FILTER_MODE = os.environ.get("QWEN_MLX_TOOL_FILTER_MODE", "repo").strip().lower()
TOOL_ALLOWLIST = {
    name.strip().lower()
    for name in os.environ.get("QWEN_MLX_TOOL_ALLOWLIST", "").split(",")
    if name.strip()
}

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)-22s %(levelname)-8s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "qwen35_mlx_server.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("qwen35_mlx_server")

app = FastAPI(title="Qwen3.5 9B MLX Server", docs_url=None, redoc_url=None)

_model: Any = None
_processor: Any = None
_config: Any = None
_draft_model: Any = None
_draft_kind: str | None = None
_load_lock = Lock()
_status_lock = Lock()
_generation_lock = asyncio.Lock()
_generation_status: dict[str, dict[str, Any]] = {}
_RECENT_STATUS_LIMIT = 25

COMPRESS_PROMPT = """You are a context compression assistant. Your task is to produce a lossy but semantically faithful summary of the conversation below.

Rules:
- Preserve technical decisions, code snippets, file paths, and command outputs when possible.
- Preserve user preferences, constraints, requirements, errors, fixes, and current state.
- Summarize repetitive exchanges concisely.
- Preserve the most recent few turns in full detail.
- Output only a JSON object with this schema:
{"summary":"...","preserved_messages":[{"role":"user|assistant","content":"..."}],"token_budget_used":0.42}
"""


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _now() -> int:
    return int(time.time())


def _now_float() -> float:
    return time.time()


def _new_generation_status(
    request_id: str,
    model_name: str,
    message_count: int,
    max_tokens: int,
    stream: bool,
) -> None:
    now = _now_float()
    with _status_lock:
        _generation_status[request_id] = {
            "id": request_id,
            "model": model_name,
            "phase": "queued",
            "message_count": message_count,
            "max_tokens": max_tokens,
            "stream": stream,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tps": 0.0,
            "generation_tps": 0.0,
            "peak_memory_gb": 0.0,
            "started_at": now,
            "updated_at": now,
            "elapsed_seconds": 0.0,
            "done": False,
            "error": None,
        }


def _update_generation_status(request_id: str | None, **updates: Any) -> None:
    if not request_id:
        return
    now = _now_float()
    with _status_lock:
        status = _generation_status.get(request_id)
        if status is None:
            return
        status.update(updates)
        status["updated_at"] = now
        status["elapsed_seconds"] = round(now - float(status["started_at"]), 3)


def _finish_generation_status(request_id: str | None, error: str | None = None) -> None:
    if not request_id:
        return
    _update_generation_status(
        request_id,
        phase="error" if error else "done",
        done=True,
        error=error,
    )
    with _status_lock:
        finished = [s for s in _generation_status.values() if s.get("done")]
        finished.sort(key=lambda s: float(s.get("updated_at", 0)))
        for old in finished[:-_RECENT_STATUS_LIMIT]:
            _generation_status.pop(str(old.get("id")), None)


def _status_snapshot() -> dict[str, Any]:
    with _status_lock:
        statuses = [dict(status) for status in _generation_status.values()]
    statuses.sort(key=lambda s: float(s.get("updated_at", 0)), reverse=True)
    return {
        "active": [s for s in statuses if not s.get("done")],
        "recent": [s for s in statuses if s.get("done")],
    }


def _generation_phase(text_segment: str) -> str:
    if "<think>" in text_segment and "</think>" not in text_segment:
        return "thinking"
    if "</think>" in text_segment:
        return "answering"
    return "answering"


def _load_model() -> tuple[Any, Any, Any]:
    global _model, _processor, _config, _draft_model, _draft_kind
    if _model is not None:
        return _model, _processor, _config

    with _load_lock:
        if _model is not None:
            return _model, _processor, _config

        apply_mlx_memory_limit(logger)
        start = time.monotonic()
        logger.info("Loading MLX VLM model weights: %s", MODEL_ID)
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        _model, _processor = load(MODEL_ID)
        logger.info("Loading MLX VLM model config: %s", MODEL_ID)
        _config = load_config(MODEL_ID)
        if DEFAULT_DRAFT_MODEL:
            logger.info(
                "Loading speculative draft model (%s): %s",
                DEFAULT_DRAFT_KIND or "auto",
                DEFAULT_DRAFT_MODEL,
            )
            from mlx_vlm.speculative.drafters import load_drafter

            _draft_model, _draft_kind = load_drafter(
                DEFAULT_DRAFT_MODEL,
                kind=DEFAULT_DRAFT_KIND,
            )
            logger.info("Speculative decoding enabled with draft kind: %s", _draft_kind)
        logger.info("MLX VLM model weights loaded in %.1fs", time.monotonic() - start)
        return _model, _processor, _config


@app.on_event("startup")
async def preload_model_on_startup() -> None:
    logger.info("Backend startup: preloading model weights before accepting traffic")
    _load_model()


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _image_urls(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    urls: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        value = part.get("image_url")
        if isinstance(value, dict):
            url = value.get("url")
        else:
            url = value
        if url:
            urls.append(str(url))
    return urls


def _data_uri_to_file(data_uri: str, tmp_dir: Path) -> str:
    header, encoded = data_uri.split(",", 1)
    suffix = ".png"
    if "jpeg" in header or "jpg" in header:
        suffix = ".jpg"
    elif "webp" in header:
        suffix = ".webp"
    path = tmp_dir / f"image-{uuid.uuid4().hex}{suffix}"
    path.write_bytes(base64.b64decode(encoded))
    return str(path)


def _prepare_images(urls: list[str]) -> tuple[list[str], tempfile.TemporaryDirectory[str] | None]:
    if not urls:
        return [], None
    tmp = tempfile.TemporaryDirectory(prefix="qwen35-mlx-images-")
    tmp_dir = Path(tmp.name)
    images: list[str] = []
    for url in urls:
        if url.startswith("data:") and "," in url:
            images.append(_data_uri_to_file(url, tmp_dir))
        else:
            images.append(url)
    return images, tmp


def _normalize_tool_call(tool_call: Any) -> Any:
    if not isinstance(tool_call, dict):
        return tool_call
    normalized = dict(tool_call)
    fn = normalized.get("function")
    if isinstance(fn, dict):
        new_fn = dict(fn)
        args = new_fn.get("arguments", {})
        if isinstance(args, str):
            try:
                new_fn["arguments"] = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                new_fn["arguments"] = {}
        normalized["function"] = new_fn
    return normalized


def _prepare_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    prepared: list[dict[str, Any]] = []
    images: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "user")
        content = message.get("content")
        images.extend(_image_urls(content))
        prepared_message: dict[str, Any] = {"role": role, "content": content}
        if "tool_calls" in message and message["tool_calls"] is not None:
            tool_calls = message["tool_calls"]
            if isinstance(tool_calls, list):
                prepared_message["tool_calls"] = [
                    _normalize_tool_call(tool_call) for tool_call in tool_calls
                ]
            else:
                prepared_message["tool_calls"] = tool_calls
        for key in ("tool_call_id", "name"):
            if message.get(key) is not None:
                prepared_message[key] = message[key]
        prepared.append(prepared_message)
    return prepared, images


def _format_prompt(
    processor: Any,
    config: Any,
    messages: list[dict[str, Any]],
    image_count: int,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    from mlx_vlm.prompt_utils import apply_chat_template

    try:
        return apply_chat_template(
            processor,
            config,
            messages,
            num_images=image_count,
            tools=tools,
        )
    except TypeError:
        return apply_chat_template(processor, config, messages, num_images=image_count)


def _extract_generated_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    for attr in ("text", "response", "content"):
        value = getattr(output, attr, None)
        if isinstance(value, str):
            return value
    return str(output)


def _load_tool_module(processor: Any) -> Any | None:
    try:
        from mlx_vlm.tool_parsers import _infer_tool_parser_from_processor, load_tool_module

        parser_type = _infer_tool_parser_from_processor(processor)
        if not parser_type:
            return None
        return load_tool_module(parser_type)
    except Exception as exc:
        logger.warning("Tool parser unavailable: %s", exc)
        return None


def _process_tool_calls(model_output: str, tool_module: Any, tools: list[dict[str, Any]]) -> dict[str, Any]:
    called_tools: list[dict[str, Any]] = []
    remaining = model_output
    tool_call_start = getattr(tool_module, "tool_call_start", "")
    tool_call_end = getattr(tool_module, "tool_call_end", "")
    if not tool_call_start or tool_call_start not in model_output:
        return {"calls": called_tools, "remaining_text": remaining}

    if tool_call_end == "":
        pattern = re.compile(f"{re.escape(tool_call_start)}.*?(?:\n|$)", re.DOTALL)
    else:
        pattern = re.compile(
            f"{re.escape(tool_call_start)}.*?{re.escape(tool_call_end)}",
            re.DOTALL,
        )

    matches = re.findall(pattern, model_output)
    if not matches:
        return {"calls": called_tools, "remaining_text": remaining}

    remaining = re.sub(pattern, " ", model_output).strip()
    for index, match in enumerate(matches):
        call = (
            match.strip()
            .removeprefix(tool_call_start)
            .removesuffix(tool_call_end)
        )
        try:
            tool_call = tool_module.parse_tool_call(call, tools)
            args = tool_call["arguments"]
            called_tools.append(
                {
                    "type": "function",
                    "index": index,
                    "id": f"call_{uuid.uuid4().hex}",
                    "function": {
                        "name": str(tool_call["name"]).strip(),
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                }
            )
        except Exception as exc:
            logger.warning("Invalid tool call from model output: %s (%s)", call, exc)
    return {"calls": called_tools, "remaining_text": remaining}


def _clean_tool_remaining_text(text: str) -> str | None:
    cleaned = re.sub(r"<\|[^>]+\|>|<[^>]+>", "", text or "").strip()
    return cleaned or None


_REPO_TOOL_PATTERNS: dict[str, tuple[str, ...]] = {
    "readFiles": (
        "read_file",
        "readfile",
        "read_files",
        "readfiles",
        "open_file",
        "get_file",
        "file_read",
        "view_file",
    ),
    "createFiles": (
        "create_file",
        "createfile",
        "create_files",
        "createfiles",
        "new_file",
        "make_file",
        "add_file",
    ),
    "editFiles": (
        "edit_file",
        "editfile",
        "edit_files",
        "editfiles",
        "replace_string_in_file",
        "insert_edit_into_file",
        "apply_patch",
        "write_file",
        "update_file",
        "modify_file",
    ),
    "search": (
        "grep",
        "grep_search",
        "file_search",
        "find_files",
        "find_file",
        "list_dir",
        "list_directory",
        "repo_search",
        "search_files",
    ),
}


def _tool_name(tool: dict[str, Any]) -> str:
    function = tool.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    return str(tool.get("name") or "")


def _normalize_tool_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _repo_tool_bucket(tool_name: str) -> str | None:
    normalized = _normalize_tool_name(tool_name)
    if not normalized:
        return None
    if TOOL_ALLOWLIST:
        return "allowlist" if normalized in TOOL_ALLOWLIST else None
    for bucket, patterns in _REPO_TOOL_PATTERNS.items():
        if any(pattern in normalized for pattern in patterns):
            return bucket
    return None


def _filter_repo_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools or TOOL_FILTER_MODE in {"", "all", "off", "none"}:
        return tools

    kept: list[dict[str, Any]] = []
    kept_by_bucket: dict[str, list[str]] = {
        "readFiles": [],
        "createFiles": [],
        "editFiles": [],
        "search": [],
        "allowlist": [],
    }
    dropped_names: list[str] = []

    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = _tool_name(tool)
        bucket = _repo_tool_bucket(name)
        if bucket:
            kept.append(tool)
            kept_by_bucket.setdefault(bucket, []).append(name)
        else:
            dropped_names.append(name or "<unnamed>")

    if not kept:
        logger.warning(
            "tool filter kept 0/%s tools; falling back to all tools. incoming_names=%s",
            len(tools),
            [_tool_name(tool) for tool in tools[:80] if isinstance(tool, dict)],
        )
        return tools

    logger.info(
        "tool filter mode=%s kept=%s/%s readFiles=%s createFiles=%s editFiles=%s search=%s dropped=%s",
        TOOL_FILTER_MODE,
        len(kept),
        len(tools),
        kept_by_bucket.get("readFiles", []),
        kept_by_bucket.get("createFiles", []),
        kept_by_bucket.get("editFiles", []),
        kept_by_bucket.get("search", []),
        len(dropped_names),
    )
    return kept


def _tool_choice_disables_tools(tool_choice: Any) -> bool:
    return tool_choice == "none" or (
        isinstance(tool_choice, dict) and tool_choice.get("type") == "none"
    )


def _tool_choice_hint(tool_choice: Any) -> str | None:
    if tool_choice == "required" or (
        isinstance(tool_choice, dict) and tool_choice.get("type") == "required"
    ):
        return "You must answer by calling one of the available tools."
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function") or {}
        name = function.get("name")
        if name:
            return f"You must answer by calling the tool named {name}."
    return None


def _apply_tool_choice_hint(
    messages: list[dict[str, Any]],
    tool_choice: Any,
) -> list[dict[str, Any]]:
    hint = _tool_choice_hint(tool_choice)
    if not hint:
        return messages
    return [{"role": "system", "content": hint}, *messages]


def _run_generation(
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    request_id: str | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str | None, dict[str, int], list[dict[str, Any]] | None]:
    _update_generation_status(request_id, phase="loading_model")
    model, processor, config = _load_model()
    _update_generation_status(request_id, phase="preparing_prompt")
    prompt_messages, image_urls = _prepare_messages(messages)
    images, tmp = _prepare_images(image_urls)
    image_arg: Any = images if len(images) != 1 else images[0]

    try:
        formatted_prompt = _format_prompt(processor, config, prompt_messages, len(images), tools)
        tool_module = _load_tool_module(processor) if tools else None
        from mlx_vlm import generate, stream_generate

        kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if _draft_model is not None:
            kwargs["draft_model"] = _draft_model
            kwargs["draft_kind"] = _draft_kind or "dflash"
            if DEFAULT_DRAFT_BLOCK_SIZE:
                kwargs["draft_block_size"] = int(DEFAULT_DRAFT_BLOCK_SIZE)
        output: Any
        generated_segments: list[str] = []
        last_progress_log = time.monotonic()
        _update_generation_status(
            request_id,
            phase="prefill",
            prompt_tokens=_estimate_tokens(json.dumps(prompt_messages, ensure_ascii=False)),
            image_count=len(images),
        )
        try:
            if images:
                stream = stream_generate(
                    model,
                    processor,
                    prompt=formatted_prompt,
                    image=image_arg,
                    **kwargs,
                )
            else:
                stream = stream_generate(
                    model,
                    processor,
                    prompt=formatted_prompt,
                    **kwargs,
                )
            for chunk in stream:
                segment = _extract_generated_text(chunk)
                if segment:
                    generated_segments.append(segment)
                phase = _generation_phase(segment)
                completion_tokens = int(getattr(chunk, "generation_tokens", 0) or 0)
                generation_tps = round(float(getattr(chunk, "generation_tps", 0.0) or 0.0), 2)
                _update_generation_status(
                    request_id,
                    phase=phase,
                    prompt_tokens=int(
                        getattr(chunk, "prompt_tokens", 0)
                        or _estimate_tokens(json.dumps(prompt_messages, ensure_ascii=False))
                    ),
                    completion_tokens=completion_tokens,
                    total_tokens=int(getattr(chunk, "total_tokens", 0) or 0),
                    prompt_tps=round(float(getattr(chunk, "prompt_tps", 0.0) or 0.0), 2),
                    generation_tps=generation_tps,
                    peak_memory_gb=round(float(getattr(chunk, "peak_memory", 0.0) or 0.0), 3),
                )
                if request_id and time.monotonic() - last_progress_log >= 1:
                    logger.info(
                        "generation progress id=%s phase=%s completion_tokens=%s tps=%.2f",
                        request_id,
                        phase,
                        completion_tokens,
                        generation_tps,
                    )
                    last_progress_log = time.monotonic()
            output = "".join(generated_segments)
        except TypeError:
            try:
                if images:
                    output = generate(
                        model,
                        processor,
                        formatted_prompt,
                        image_arg,
                        **kwargs,
                    )
                else:
                    output = generate(model, processor, formatted_prompt, **kwargs)
            except TypeError:
                if images:
                    output = generate(
                        model,
                        processor,
                        formatted_prompt,
                        image_arg,
                        max_tokens=max_tokens,
                    )
                else:
                    output = generate(model, processor, formatted_prompt, max_tokens=max_tokens)

        text = _extract_generated_text(output).strip()
        parsed_tool_calls = None
        if tool_module is not None and tools:
            parsed = _process_tool_calls(text, tool_module, tools)
            if parsed["calls"]:
                parsed_tool_calls = parsed["calls"]
                text = _clean_tool_remaining_text(parsed["remaining_text"]) or ""

        usage = {
            "prompt_tokens": _estimate_tokens(json.dumps(prompt_messages, ensure_ascii=False)),
            "completion_tokens": _estimate_tokens(text),
            "total_tokens": _estimate_tokens(json.dumps(prompt_messages, ensure_ascii=False))
            + _estimate_tokens(text),
        }
        _update_generation_status(
            request_id,
            phase="done",
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        )
        return text or None, usage, parsed_tool_calls
    finally:
        if tmp is not None:
            tmp.cleanup()


async def _generate_async(
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    request_id: str | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str | None, dict[str, int], list[dict[str, Any]] | None]:
    async with _generation_lock:
        return _run_generation(
            messages,
            max_tokens,
            temperature,
            top_p,
            request_id,
            tools,
        )


def _chat_response(
    model: str,
    content: str | None,
    usage: dict[str, int],
    response_id: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": response_id or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": _now(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": usage,
    }


def _stream_response(
    model: str,
    content: str | None,
    usage: dict[str, int],
    response_id: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> StreamingResponse:
    async def events():
        chunk_id = response_id or f"chatcmpl-{uuid.uuid4().hex}"
        first = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": _now(),
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first)}\n\n"
        if content:
            body = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": _now(),
                "model": model,
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(body)}\n\n"
        if tool_calls:
            tool_body = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": _now(),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": tool_calls},
                        "finish_reason": "tool_calls",
                    }
                ],
            }
            yield f"data: {json.dumps(tool_body)}\n\n"
        final = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": _now(),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": None if tool_calls else "stop",
                }
            ],
            "usage": usage,
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": MODEL_ID,
        "loaded": _model is not None,
        "speculative_decoding": _draft_model is not None,
        "draft_kind": _draft_kind,
    }


@app.get("/status")
async def status():
    return _status_snapshot()


@app.get("/status/{request_id}")
async def request_status(request_id: str):
    with _status_lock:
        current = _generation_status.get(request_id)
        if current is None:
            return JSONResponse({"error": "request status not found"}, status_code=404)
        return dict(current)


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "mlx-community",
            },
            {
                "id": "qwen3.5-9b-mlx-4bit",
                "object": "model",
                "created": 0,
                "owned_by": "local",
            },
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            return JSONResponse({"error": "messages must be a list"}, status_code=400)

        model_name = body.get("model") or MODEL_ID
        max_tokens = int(
            body.get("max_tokens")
            or body.get("max_completion_tokens")
            or DEFAULT_MAX_TOKENS
        )
        temperature = float(
            DEFAULT_TEMPERATURE if body.get("temperature") is None else body.get("temperature")
        )
        top_p = float(DEFAULT_TOP_P if body.get("top_p") is None else body.get("top_p"))
        tools = body.get("tools") or None
        if tools is not None and not isinstance(tools, list):
            return JSONResponse({"error": "tools must be a list"}, status_code=400)
        tool_choice = body.get("tool_choice")
        filtered_tools = _filter_repo_tools(tools)
        generation_tools = None if _tool_choice_disables_tools(tool_choice) else filtered_tools
        generation_messages = (
            _apply_tool_choice_hint(messages, tool_choice) if generation_tools else messages
        )
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        stream = bool(body.get("stream"))
        _new_generation_status(
            request_id,
            model_name,
            len(generation_messages),
            max_tokens,
            stream,
        )

        logger.info(
            "chat request id=%s model=%s messages=%s tools=%s raw_tools=%s stream=%s",
            request_id,
            model_name,
            len(generation_messages),
            len(generation_tools or []),
            len(tools or []),
            stream,
        )
        content, usage, tool_calls = await _generate_async(
            generation_messages,
            max_tokens,
            temperature,
            top_p,
            request_id,
            generation_tools,
        )
        _finish_generation_status(request_id)

        if stream:
            return _stream_response(model_name, content, usage, request_id, tool_calls)
        return _chat_response(model_name, content, usage, request_id, tool_calls)
    except Exception as exc:
        if "request_id" in locals():
            _finish_generation_status(request_id, str(exc))
        logger.error("chat completion failed: %s", exc)
        logger.error(traceback.format_exc())
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.post("/compress")
async def compress(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    target_tokens = body.get("target_tokens", 8192)
    compress_messages = [
        {"role": "system", "content": COMPRESS_PROMPT},
        {"role": "user", "content": json.dumps(messages, ensure_ascii=False, indent=2)},
    ]
    content, _usage, _tool_calls = await _generate_async(
        compress_messages,
        max_tokens=min(int(target_tokens), DEFAULT_MAX_TOKENS),
        temperature=0.1,
        top_p=0.8,
    )
    raw = (content or "").strip()
    for fence in ("```json", "```JSON", "```"):
        if raw.startswith(fence):
            raw = raw[len(fence):].strip()
        if raw.endswith(fence):
            raw = raw[: -len(fence)].strip()
    try:
        compressed = json.loads(raw)
    except json.JSONDecodeError:
        compressed = {
            "summary": raw,
            "preserved_messages": [],
            "token_budget_used": None,
        }
    return {
        "compressed": compressed,
        "original_message_count": len(messages),
        "target_tokens": target_tokens,
    }


@app.post("/compress/stream")
async def compress_stream(request: Request):
    result = await compress(request)

    async def events():
        yield f"data: {json.dumps(result)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


async def _analyze_image_payload(image_url: str, prompt: str) -> dict[str, str]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    content, _usage, _tool_calls = await _generate_async(
        messages,
        max_tokens=2048,
        temperature=DEFAULT_TEMPERATURE,
        top_p=DEFAULT_TOP_P,
    )
    return {"description": content or ""}


@app.post("/v1/chat/image")
async def analyze_image(request: Request):
    content_type = request.headers.get("content-type", "")
    image_url: str | None = None
    prompt = "Describe this image in detail."

    if "multipart/form-data" in content_type:
        form = await request.form()
        prompt = str(form.get("prompt") or prompt)
        upload = form.get("image")
        if upload is not None and hasattr(upload, "read"):
            image_bytes = await upload.read()
            image_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("utf-8")
    else:
        body = await request.json()
        image_url = body.get("image_url")
        prompt = body.get("prompt", prompt)

    if not image_url:
        return JSONResponse({"error": "image_url or multipart image is required"}, status_code=400)

    return await _analyze_image_payload(image_url, prompt)


@app.post("/v1/chat/image_base64")
async def analyze_image_base64(request: Request):
    body = await request.json()
    image_base64 = body.get("image_base64")
    if not image_base64:
        return JSONResponse({"error": "image_base64 is required"}, status_code=400)
    if not str(image_base64).startswith("data:"):
        image_base64 = "data:image/png;base64," + str(image_base64)
    prompt = body.get("prompt", "Describe this image in detail.")
    return await _analyze_image_payload(str(image_base64), prompt)


def run() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    run()

"""Shared MLX memory limit helpers."""

from __future__ import annotations

import logging
import os

_memory_limit_applied = False


def _system_memory_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 0


def _format_bytes(num_bytes: int) -> str:
    return f"{num_bytes / 1024**3:.2f} GiB"


def _parse_fraction(raw: str) -> float:
    text = raw.strip()
    if text.endswith("%"):
        value = float(text[:-1]) / 100
    else:
        value = float(text)
        if 1 < value <= 100:
            value = value / 100
    if not 0 < value <= 1:
        raise ValueError("QWEN_MLX_MEMORY_FRACTION must be > 0 and <= 1")
    return value


def _memory_limit_bytes() -> int:
    explicit_limit = os.environ.get("QWEN_MLX_MEMORY_LIMIT_BYTES")
    if explicit_limit:
        return int(explicit_limit)

    fraction = _parse_fraction(os.environ.get("QWEN_MLX_MEMORY_FRACTION", "0.10"))
    total_memory = _system_memory_bytes()
    if total_memory <= 0:
        raise RuntimeError("Could not determine system memory for MLX memory cap")
    return int(total_memory * fraction)


def apply_mlx_memory_limit(logger: logging.Logger) -> int | None:
    """Apply the configured per-process MLX memory limit before loading models."""
    global _memory_limit_applied
    if _memory_limit_applied:
        return None

    limit_bytes = _memory_limit_bytes()
    import mlx.core as mx

    if hasattr(mx, "metal") and not mx.metal.is_available():
        logger.warning("MLX Metal device is not available; memory limit was not applied")
        _memory_limit_applied = True
        return None

    try:
        previous_limit = mx.set_memory_limit(limit_bytes)
    except RuntimeError as exc:
        if "No Metal device available" not in str(exc) and "metal::load_device" not in str(exc):
            raise
        logger.warning("MLX Metal device is not available; memory limit was not applied")
        _memory_limit_applied = True
        return None

    logger.info(
        "MLX memory limit set to %s (%d bytes); previous limit: %s",
        _format_bytes(limit_bytes),
        limit_bytes,
        _format_bytes(previous_limit) if previous_limit else previous_limit,
    )
    _memory_limit_applied = True
    return limit_bytes

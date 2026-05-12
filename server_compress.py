#!/usr/bin/env python3
"""Plain LiteLLM proxy for the local Qwen MLX backend."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from litellm.proxy.proxy_cli import ProxyInitializationHelpers, run_server

ROOT_DIR = Path(__file__).parent
APP_DIR = Path(os.environ.get("QWEN_MLX_APP_DIR", Path.cwd())).resolve()
CONFIG_PATH = Path(
    os.environ.get("LITE_LLM_CONFIG_PATH", APP_DIR / "lite_llm_config.yaml")
)
if not CONFIG_PATH.exists() and (ROOT_DIR / "lite_llm_config.yaml").exists():
    CONFIG_PATH = ROOT_DIR / "lite_llm_config.yaml"
LOG_DIR = Path(os.environ.get("QWEN_MLX_LOG_DIR", APP_DIR / "logs"))
LOG_DIR.mkdir(exist_ok=True)

LITELLM_HOST = os.environ.get("LITE_LLM_PROXY_HOST", "127.0.0.1")
LITELLM_PORT = os.environ.get("LITE_LLM_PROXY_PORT", "11111")
LITELLM_LOG = os.environ.get("LITELLM_LOG", "INFO")

logging.basicConfig(
    level=getattr(logging, LITELLM_LOG.upper(), logging.INFO),
    format="%(asctime)s %(name)-22s %(levelname)-8s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "litellm_proxy.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("server_compress")


def _drop_invalid_bool_env(var_name: str) -> None:
    value = os.environ.get(var_name)
    if value is None:
        return

    valid_bool_values = {"1", "0", "true", "false", "yes", "no", "on", "off"}
    if value.lower() in valid_bool_values:
        return

    logger.info("Ignoring %s=%r for LiteLLM; expected a boolean", var_name, value)
    os.environ.pop(var_name, None)


def _get_uvicorn_loop_type() -> str:
    """Choose a uvicorn loop that works with the current Python/runtime."""
    configured_loop = os.environ.get("LITELLM_UVICORN_LOOP")
    if configured_loop:
        return configured_loop

    try:
        import uvloop  # noqa: F401
    except Exception as exc:
        logger.info("Using asyncio uvicorn loop; uvloop is unavailable: %s", exc)
        return "asyncio"

    return "uvloop"


def main() -> None:
    """Console-script entry point for `qwen-compress`."""
    os.environ.pop("LITELLM_MASTER_KEY", None)
    os.environ.pop("LITELLM_SALT_KEY", None)
    os.environ["CONFIG_FILE_PATH"] = str(CONFIG_PATH)
    for var_name in ("DEBUG", "DETAILED_DEBUG", "ENFORCE_PRISMA_MIGRATION_CHECK"):
        _drop_invalid_bool_env(var_name)

    logger.info("Starting plain LiteLLM proxy on %s:%s", LITELLM_HOST, LITELLM_PORT)
    logger.info("Config: %s", CONFIG_PATH)

    ProxyInitializationHelpers._get_loop_type = staticmethod(_get_uvicorn_loop_type)

    run_server(
        args=[
            "--config",
            str(CONFIG_PATH),
            "--host",
            LITELLM_HOST,
            "--port",
            LITELLM_PORT,
        ],
        standalone_mode=False,
    )


if __name__ == "__main__":
    main()

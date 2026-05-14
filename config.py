"""LLM configuration management for Bird SQL Agent.

Provides LLMConfig dataclass, .env persistence, API key masking,
and connection testing against OpenAI-compatible endpoints.

Dual-config support (governance + generation) with backward-compatible
auto-migration from the old single-config format.
"""

import os
from dataclasses import dataclass, field
from typing import Any

import httpx
from dotenv import dotenv_values

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

# Legacy single-config env vars
ENV_ENDPOINT = "LLM_ENDPOINT"
ENV_API_KEY = "LLM_API_KEY"
ENV_MODEL = "LLM_MODEL"

# Governance LLM env vars
ENV_GOV_ENDPOINT = "LLM_GOV_ENDPOINT"
ENV_GOV_API_KEY = "LLM_GOV_API_KEY"
ENV_GOV_MODEL = "LLM_GOV_MODEL"
ENV_GOV_THINKING = "LLM_GOV_THINKING"
ENV_GOV_REASONING_EFFORT = "LLM_GOV_REASONING_EFFORT"

# Generation LLM env vars
ENV_GEN_ENDPOINT = "LLM_GEN_ENDPOINT"
ENV_GEN_API_KEY = "LLM_GEN_API_KEY"
ENV_GEN_MODEL = "LLM_GEN_MODEL"
ENV_GEN_THINKING = "LLM_GEN_THINKING"
ENV_GEN_REASONING_EFFORT = "LLM_GEN_REASONING_EFFORT"

# App-level env vars
ENV_NUM_CANDIDATES = "NUM_CANDIDATES"
ENV_PROMPT_STRATEGY = "PROMPT_STRATEGY"

# Default model constants
DEFAULT_GOV_MODEL = "deepseek-v4-pro"
DEFAULT_GEN_MODEL = "deepseek-v4-flash"


def _str_to_bool(val: str) -> bool:
    """Convert a string to a boolean, case-insensitively."""
    return val.strip().lower() in ("1", "true", "yes", "on")


def _bool_to_str(val: bool) -> str:
    return "true" if val else "false"


@dataclass
class LLMConfig:
    """Configuration for an OpenAI-compatible LLM API endpoint."""

    endpoint: str = ""
    api_key: str = ""
    model: str = ""
    thinking: bool = False
    reasoning_effort: str = "high"


@dataclass
class AppConfig:
    """Application-level configuration with dual LLM configs.

    Attributes
    ----------
    governance : LLMConfig
        The governance/review LLM (typically a stronger model with thinking enabled).
    generation : LLMConfig
        The generation LLM (typically a faster model).
    num_candidates : int
        Number of candidate SQL queries to generate.
    prompt_strategy : str
        Prompt strategy name (e.g. "zero_shot", "few_shot", "cot").
    """

    governance: LLMConfig = field(default_factory=lambda: LLMConfig(
        model=DEFAULT_GOV_MODEL, thinking=True, reasoning_effort="high",
    ))
    generation: LLMConfig = field(default_factory=lambda: LLMConfig(
        model=DEFAULT_GEN_MODEL, thinking=False, reasoning_effort="high",
    ))
    num_candidates: int = 1
    prompt_strategy: str = "zero_shot"

    @staticmethod
    def default() -> "AppConfig":
        """Return an AppConfig with sensible defaults."""
        return AppConfig(
            governance=LLMConfig(
                model=DEFAULT_GOV_MODEL, thinking=True, reasoning_effort="high",
            ),
            generation=LLMConfig(
                model=DEFAULT_GEN_MODEL, thinking=False, reasoning_effort="high",
            ),
        )

    # ── Backward-compatible attribute delegation ────────────────
    # Existing code accesses cfg.endpoint / cfg.api_key / cfg.model
    # directly on the result of load_config().  Delegate those to
    # the generation config so old callers continue to work.

    def __getattr__(self, name: str) -> Any:
        if name in ("endpoint", "api_key", "model"):
            return getattr(self.generation, name)
        msg = f"{type(self).__name__!r} object has no attribute {name!r}"
        raise AttributeError(msg)


def load_config() -> AppConfig:
    """Load LLM configuration from the ``.env`` file.

    Returns an :class:`AppConfig` with default values if the file does not
    exist or environment variables are missing.

    Backward compatibility
    ----------------------
    If only the old ``LLM_ENDPOINT`` / ``LLM_API_KEY`` / ``LLM_MODEL``
    variables exist (no ``LLM_GEN_*`` vars), the generation configuration
    is auto-populated from them, and governance uses its built-in defaults.
    """
    if not os.path.exists(ENV_PATH):
        return AppConfig.default()

    values = dotenv_values(ENV_PATH)

    # Check if the new dual format is present (presence of GEN vars)
    has_gen = bool(values.get(ENV_GEN_ENDPOINT)) or bool(values.get(ENV_GEN_API_KEY))

    if has_gen:
        # ── New dual format ────────────────────────────────────
        governance = LLMConfig(
            endpoint=values.get(ENV_GOV_ENDPOINT) or "",
            api_key=values.get(ENV_GOV_API_KEY) or "",
            model=values.get(ENV_GOV_MODEL) or DEFAULT_GOV_MODEL,
            thinking=_str_to_bool(values.get(ENV_GOV_THINKING) or "true"),
            reasoning_effort=values.get(ENV_GOV_REASONING_EFFORT) or "high",
        )
        generation = LLMConfig(
            endpoint=values.get(ENV_GEN_ENDPOINT) or "",
            api_key=values.get(ENV_GEN_API_KEY) or "",
            model=values.get(ENV_GEN_MODEL) or DEFAULT_GEN_MODEL,
            thinking=_str_to_bool(values.get(ENV_GEN_THINKING) or "false"),
            reasoning_effort=values.get(ENV_GEN_REASONING_EFFORT) or "high",
        )
    else:
        # ── Old single-LLM format — auto-migrate ────────────────
        old_endpoint = values.get(ENV_ENDPOINT) or ""
        old_api_key = values.get(ENV_API_KEY) or ""
        old_model = values.get(ENV_MODEL) or ""

        # Populate generation from old vars; governance gets defaults.
        governance = LLMConfig(
            model=DEFAULT_GOV_MODEL, thinking=True, reasoning_effort="high",
        )
        generation = LLMConfig(
            endpoint=old_endpoint,
            api_key=old_api_key,
            model=old_model or DEFAULT_GEN_MODEL,
            thinking=False,
            reasoning_effort="high",
        )

    num_candidates_str = values.get(ENV_NUM_CANDIDATES) or ""
    try:
        num_candidates = int(num_candidates_str)
    except (ValueError, TypeError):
        num_candidates = 1

    return AppConfig(
        governance=governance,
        generation=generation,
        num_candidates=num_candidates,
        prompt_strategy=values.get(ENV_PROMPT_STRATEGY) or "zero_shot",
    )


def save_config(app_config: AppConfig) -> None:
    """Persist the full dual-LLM configuration to the ``.env`` file.

    Overwrites any existing file at :data:`ENV_PATH`.  All 12 environment
    variables are written, including the old single-config vars (removed
    from the file — only the new dual-format vars are kept).
    """
    with open(ENV_PATH, "w") as f:
        f.write(f"{ENV_GOV_ENDPOINT}={app_config.governance.endpoint}\n")
        f.write(f"{ENV_GOV_API_KEY}={app_config.governance.api_key}\n")
        f.write(f"{ENV_GOV_MODEL}={app_config.governance.model}\n")
        f.write(f"{ENV_GOV_THINKING}={_bool_to_str(app_config.governance.thinking)}\n")
        f.write(f"{ENV_GOV_REASONING_EFFORT}={app_config.governance.reasoning_effort}\n")
        f.write(f"{ENV_GEN_ENDPOINT}={app_config.generation.endpoint}\n")
        f.write(f"{ENV_GEN_API_KEY}={app_config.generation.api_key}\n")
        f.write(f"{ENV_GEN_MODEL}={app_config.generation.model}\n")
        f.write(f"{ENV_GEN_THINKING}={_bool_to_str(app_config.generation.thinking)}\n")
        f.write(f"{ENV_GEN_REASONING_EFFORT}={app_config.generation.reasoning_effort}\n")
        f.write(f"{ENV_NUM_CANDIDATES}={app_config.num_candidates}\n")
        f.write(f"{ENV_PROMPT_STRATEGY}={app_config.prompt_strategy}\n")


def mask_key(key: str) -> str:
    """Mask an API key for safe display.

    - Keys shorter than 8 characters → ``***``
    - Otherwise → first 3 characters + ``***`` + last 4 characters

    Examples:
        ``mask_key("sk-proj-a1b2c3d4e5f6g7h8")`` → ``"sk-***g7h8"``
        ``mask_key("short")`` → ``"***"``
    """
    if len(key) < 8:
        return "***"
    return key[:3] + "***" + key[-4:]


def test_connection(config: LLMConfig, timeout: float = 10.0) -> tuple[bool, str]:
    """Verify connectivity to the configured LLM API endpoint.

    Tries the ``/v1/chat/completions`` endpoint first with ``max_tokens=1``.
    If the server responds with 404/405, falls back to ``/v1/models`` (some
    providers only support this route).

    Returns a ``(success, message)`` tuple.  Messages are guaranteed to be
    free of the configured API key and are truncated to 200 characters.
    """
    if not config.endpoint:
        return False, "Endpoint is not configured"

    base = config.endpoint.rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key}",
    }

    try:
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": config.model or "default",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)

        if resp.status_code == 200:
            return True, f"连接成功！Model: {config.model}"

        if resp.status_code in (404, 405):
            url2 = f"{base}/v1/models"
            resp2 = httpx.get(url2, headers=headers, timeout=timeout)
            if resp2.status_code == 200:
                return True, f"连接成功！Model: {config.model}"
            return False, _safe_error_msg(resp2, config.api_key)

        return False, _safe_error_msg(resp, config.api_key)

    except httpx.TimeoutException:
        return False, "Connection timed out"
    except httpx.ConnectError:
        return False, "Connection refused — check endpoint URL"
    except Exception as exc:
        msg = str(exc)[:200]
        if config.api_key and config.api_key in msg:
            msg = msg.replace(config.api_key, "***")
        return False, msg


def _safe_error_msg(response: httpx.Response, api_key: str = "") -> str:
    """Extract a human-readable error message while scrubbing the API key."""
    try:
        body = response.json()
        msg = (
            body.get("error", {}).get("message", "")
            or body.get("error", "")
            or response.text
        )
    except Exception:
        msg = response.text

    msg = str(msg).strip()
    if not msg:
        msg = f"HTTP {response.status_code}"

    if api_key and api_key in msg:
        msg = msg.replace(api_key, "***")
    return msg[:200]

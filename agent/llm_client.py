"""
llm_client.py — OpenAI-compatible LLM client with retry, error handling, and token estimation.

Provides the ``LLMClient`` class for making chat completion requests to any
OpenAI-compatible API endpoint, with built-in retry logic, API key scrubbing
in error messages, and a standalone ``estimate_tokens`` helper.

Usage
-----
    from agent.llm_client import LLMClient, estimate_tokens
    from config import LLMConfig

    config = LLMConfig(endpoint="https://api.openai.com", api_key="sk-...", model="gpt-4")
    client = LLMClient(config)
    reply = client.chat([{"role": "user", "content": "Hello!"}])
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from config import LLMConfig


def _scrub(msg: str, api_key: str) -> str:
    if not api_key:
        return msg
    return msg.replace(api_key, "***")


def estimate_tokens(text: str) -> int:
    return len(text) // 4


class LLMClient:
    """OpenAI-compatible chat completion client with retry and error handling."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client = httpx.Client(timeout=60.0)

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 2000,
        thinking: bool = False,
        reasoning_effort: str = "high",
    ) -> tuple[str, str | None]:
        """Send a chat completion and return (content, reasoning_content).

        Parameters
        ----------
        messages : list[dict]
            A list of message dicts with ``role`` and ``content`` keys,
            following the OpenAI Chat API format.
        temperature : float
            Sampling temperature (default ``0.0``).
        max_tokens : int
            Maximum number of tokens in the response (default ``2000``).
        thinking : bool
            Enable DeepSeek thinking mode (default ``False``).
        reasoning_effort : str
            Reasoning effort level (default ``"high"``). Ignored when
            *thinking* is ``False``.

        Returns
        -------
        tuple[str, str | None]
            A ``(content, reasoning_content)`` pair. *reasoning_content*
            is ``None`` when thinking mode is disabled or the model did
            not return a reasoning block.

        Raises
        ------
        RuntimeError
            On any failure, with a human-readable message that does **not**
            contain the raw API key and is truncated to 200 characters.
        """
        url = f"{self.config.endpoint.rstrip('/')}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if thinking:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["thinking"] = {"type": "disabled"}

        max_attempts = 2

        for attempt in range(max_attempts):
            try:
                resp = self._client.post(url, headers=headers, json=payload)

                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after is not None and attempt < max_attempts - 1:
                        wait = _parse_retry_after(retry_after)
                        time.sleep(wait)
                        continue
                    detail = _scrub(resp.text[:200], self.config.api_key)
                    raise RuntimeError(
                        f"HTTP 429: {detail}" if detail else "HTTP 429: rate limited"
                    )

                if 500 <= resp.status_code < 600:
                    if attempt < max_attempts - 1:
                        time.sleep(2**attempt)
                        continue
                    detail = _scrub(resp.text[:200], self.config.api_key)
                    raise RuntimeError(
                        f"HTTP {resp.status_code}: {detail}"
                        if detail
                        else f"HTTP {resp.status_code}"
                    )

                if 400 <= resp.status_code < 500:
                    detail = _scrub(resp.text[:200], self.config.api_key)
                    raise RuntimeError(
                        f"HTTP {resp.status_code}: {detail}"
                        if detail
                        else f"HTTP {resp.status_code}"
                    )

                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                content = choice["message"]["content"]
                reasoning = choice["message"].get("reasoning_content", None)
                return content, reasoning

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt < max_attempts - 1:
                    time.sleep(2**attempt)
                    continue
                if isinstance(e, httpx.TimeoutException):
                    raise RuntimeError("Request timed out after 60s")
                raise RuntimeError("Connection refused")

            except RuntimeError:
                raise

            except Exception as e:
                msg = str(e)[:200]
                msg = _scrub(msg, self.config.api_key)
                raise RuntimeError(msg) from e

        raise RuntimeError("All retry attempts exhausted")


def _parse_retry_after(value: str) -> int:
    try:
        return int(value)
    except (ValueError, TypeError):
        return 1

"""LLM clients. One interface; the backend is configuration, not code.

``OpenAICompatibleLLM`` speaks the ``/v1/chat/completions`` protocol, which local
servers (llama.cpp's ``llama-server``, Ollama, LM Studio, vLLM) and many hosted APIs
share. Other APIs get their own class behind the same ``LLM`` protocol later.
``ScriptedLLM`` replays canned replies so tests never need a model.
"""

from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}

# Some local models emit a reasoning block before the answer; it is never part of the answer.
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LLMError(RuntimeError):
    """The model server could not be reached or returned something unusable."""


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens the server reused from its prefix cache
    cost: float = 0.0  # as reported by the server (usage.cost), in its billing currency
    finish_reason: str = ""  # "length" means the output budget ran out
    latency_ms: float = 0.0


class LLM(Protocol):
    name: str

    def chat(
        self, messages: Sequence[Message], max_tokens: int = 512, temperature: float = 0.0
    ) -> LLMResponse: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600.0,
        connect_retries: int = 3,
    ) -> None:
        self.connect_retries = connect_retries
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.name = f"{model} @ {self.base_url}"

    def chat(
        self, messages: Sequence[Message], max_tokens: int = 512, temperature: float = 0.0
    ) -> LLMResponse:
        body = json.dumps(
            {
                "model": self.model,
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST"
        )
        for attempt in range(self.connect_retries + 1):
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                raise LLMError(f"{self.name} returned HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < self.connect_retries and _never_sent(exc):
                    time.sleep(0.5 * 2**attempt)  # 0.5, 1, 2 s: rides out a brief DNS drop
                    continue
                raise LLMError(f"Cannot reach {self.name}: {exc}") from exc
        latency = (time.perf_counter() - start) * 1000
        try:
            choice = payload["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name} returned no choices: {str(payload)[:300]}") from exc
        finish_reason = str(choice.get("finish_reason") or "")
        text = (choice.get("message") or {}).get("content") or ""
        if not text.strip() and finish_reason == "length":
            # Reasoning models can spend the whole budget before writing anything.
            raise LLMError(
                f"{self.name} used all {max_tokens} output tokens without an answer "
                "(finish_reason=length); raise the max_tokens budget"
            )
        if "message" not in choice:
            raise LLMError(f"{self.name} returned no message: {str(payload)[:300]}")
        usage = payload.get("usage") or {}
        return LLMResponse(
            text=_THINK_RE.sub("", text).strip(),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=_cached_tokens(payload),
            cost=_float(usage.get("cost")),
            finish_reason=finish_reason,
            latency_ms=round(latency, 1),
        )


def _never_sent(exc: BaseException) -> bool:
    """True when the request cannot have reached the server (DNS failure, connection
    refused), so retrying cannot bill or answer twice. Timeouts are not retried."""
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, (socket.gaierror, ConnectionRefusedError))


def _float(value: object) -> float:
    try:
        return float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _cached_tokens(payload: dict) -> int:
    """OpenAI-style ``usage.prompt_tokens_details.cached_tokens``, else llama.cpp's
    ``timings.cache_n``; 0 when the server reports neither."""
    details = (payload.get("usage") or {}).get("prompt_tokens_details") or {}
    value = details.get("cached_tokens")
    if value is None:
        value = (payload.get("timings") or {}).get("cache_n")
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class ScriptedLLM:
    """Test double: ``reply(messages) -> text``. Records every call."""

    def __init__(self, reply: Callable[[Sequence[Message]], str], name: str = "scripted") -> None:
        self.reply = reply
        self.name = name
        self.calls: list[list[Message]] = []

    def chat(
        self, messages: Sequence[Message], max_tokens: int = 512, temperature: float = 0.0
    ) -> LLMResponse:
        self.calls.append(list(messages))
        text = self.reply(messages)
        return LLMResponse(
            text=_THINK_RE.sub("", text).strip(),
            prompt_tokens=sum(len(m["content"]) // 4 for m in messages),
            completion_tokens=len(text) // 4,
        )


def get_llm(base_url: str, model: str, api_key: str | None = None, timeout: float = 600.0) -> LLM:
    return OpenAICompatibleLLM(base_url, model, api_key=api_key or None, timeout=timeout)

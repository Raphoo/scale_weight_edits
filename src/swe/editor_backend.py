"""Uniform chat interface for editor models.

Every editor -- a local model served by vLLM, GPT Luna, or Gemini 3.8 Flash --
is reached through the same OpenAI-compatible chat API. This is what makes
closed models legitimate x-axis entries: the editor never touches the target's
memory directly, it only emits code and reads tool output.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from .registry import ModelSpec

GOOGLE_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


class EditorError(RuntimeError):
    pass


@dataclass
class EditorReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    latency_s: float = 0.0


class EditorBackend:
    """Wraps one editor model behind .chat(messages)."""

    def __init__(
        self,
        spec: ModelSpec,
        base_url: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        timeout: float = 600.0,
        max_retries: int = 4,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise EditorError("pip install openai") from exc

        self.spec = spec
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        backend = spec.backend
        if backend == "vllm":
            url = base_url or os.environ.get("SWE_EDITOR_URL")
            if not url:
                raise EditorError(
                    f"editor {spec.key!r} is a local model but no vLLM base_url was "
                    "given (pass base_url= or set SWE_EDITOR_URL)"
                )
            self.model_name = spec.hf_id or spec.key
            self.client = OpenAI(base_url=url.rstrip("/"), api_key="EMPTY", timeout=timeout)
        elif backend == "openai":
            key = os.environ.get(spec.env_key or "OPENAI_API_KEY")
            if not key:
                raise EditorError(f"{spec.env_key or 'OPENAI_API_KEY'} is not set")
            self.model_name = spec.api_model or spec.key
            self.client = OpenAI(api_key=key, timeout=timeout)
        elif backend == "google":
            key = os.environ.get(spec.env_key or "GEMINI_API_KEY")
            if not key:
                raise EditorError(f"{spec.env_key or 'GEMINI_API_KEY'} is not set")
            self.model_name = spec.api_model or spec.key
            self.client = OpenAI(api_key=key, base_url=GOOGLE_OPENAI_BASE, timeout=timeout)
        else:
            raise EditorError(f"unknown backend {backend!r} for editor {spec.key!r}")

    def chat(self, messages: list[dict[str, Any]], **over: Any) -> EditorReply:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=over.get("temperature", self.temperature),
                    top_p=over.get("top_p", self.top_p),
                    max_tokens=over.get("max_tokens", self.max_tokens),
                )
            except Exception as exc:  # noqa: BLE001 - surface provider errors uniformly
                last = exc
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            choice = resp.choices[0]
            usage = getattr(resp, "usage", None)
            return EditorReply(
                text=choice.message.content or "",
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                finish_reason=choice.finish_reason or "stop",
                latency_s=time.time() - t0,
            )
        raise EditorError(f"editor {self.spec.key} failed after {self.max_retries} tries: {last}")


def wait_for_server(base_url: str, timeout_s: float = 1800.0, poll_s: float = 10.0) -> bool:
    """Block until a vLLM OpenAI-compatible server answers /models."""
    import requests

    url = base_url.rstrip("/") + "/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5).status_code == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(poll_s)
    return False

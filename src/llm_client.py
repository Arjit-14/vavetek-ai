"""Configurable LLM client supporting OpenAI-compatible endpoints (including Gemini) and local Ollama.

Provider selection is controlled purely via environment variables (e.g. LLM_PROVIDER in .env)
with no code changes. Includes timeouts, bounded retries with backoff, and API-key redaction.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import requests
from openai import OpenAI

from src.session_io import redact_secrets


class LLMClientError(RuntimeError):
    """Raised when an LLM request fails after bounded retries or is misconfigured."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class BaseLLMClient(ABC):
    """Abstract interface so live providers and offline test stubs share the exact same contract."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send conversation messages + tool definitions and return the model's response."""


class OpenAICompatibleClient(BaseLLMClient):
    """Client for OpenAI-compatible chat completions endpoints (OpenAI, Gemini, Groq, etc.)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key or api_key == "your_api_key_here":
            raise LLMClientError("OPENAI_API_KEY is missing or still set to placeholder.")
        if not model:
            raise LLMClientError("OPENAI_MODEL is not configured.")

        self._api_key = api_key
        self.model = model
        self.max_retries = max(1, int(max_retries))
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=timeout_seconds,
            max_retries=0,  # We manage bounded retries + backoff + redaction ourselves
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                resp = self.client.chat.completions.create(**kwargs)
                choice = resp.choices[0].message
                content = choice.content or ""
                parsed_calls: list[ToolCall] = []

                for tc in choice.tool_calls or []:
                    raw_args = tc.function.arguments or "{}"
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    extra_content = getattr(tc, "extra_content", None)
                    if extra_content is None and hasattr(tc, "model_extra") and isinstance(tc.model_extra, dict):
                        extra_content = tc.model_extra.get("extra_content")
                    parsed_calls.append(
                        ToolCall(
                            id=str(tc.id or f"call_{len(parsed_calls) + 1}"),
                            name=str(tc.function.name),
                            arguments=args,
                            extra_content=extra_content,
                        )
                    )

                return LLMResponse(content=content, tool_calls=parsed_calls)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))

        safe_msg = redact_secrets(str(last_err), [self._api_key])
        raise LLMClientError(
            f"OpenAI-compatible LLM request failed after {self.max_retries} attempts: {safe_msg}"
        ) from None


class OllamaClient(BaseLLMClient):
    """Client for a local Ollama server (/api/chat) with tool calling."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        if not model:
            raise LLMClientError("OLLAMA_MODEL is not configured.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        # Convert tool-call messages into Ollama's expected format
        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("tool_calls"):
                tc_list = []
                for tc in msg["tool_calls"]:
                    fn = tc["function"]
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    tc_list.append({"function": {"name": fn["name"], "arguments": args}})
                ollama_messages.append(
                    {"role": "assistant", "content": msg.get("content", ""), "tool_calls": tc_list}
                )
            elif role == "tool":
                ollama_messages.append({"role": "tool", "content": msg.get("content", "")})
            else:
                ollama_messages.append({"role": role, "content": msg.get("content", "")})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        if tools:
            payload["tools"] = tools

        url = f"{self.base_url}/api/chat"
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
                resp.raise_for_status()
                data = resp.json()
                message = data.get("message", {})
                content = message.get("content") or ""
                parsed_calls: list[ToolCall] = []
                for idx, tc in enumerate(message.get("tool_calls") or [], start=1):
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    parsed_calls.append(
                        ToolCall(
                            id=f"ollama_call_{idx}",
                            name=str(fn.get("name", "")),
                            arguments=args,
                        )
                    )
                return LLMResponse(content=content, tool_calls=parsed_calls)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 4.0))

        raise LLMClientError(
            f"Ollama request to {url} failed after {self.max_retries} attempts: {last_err}"
        ) from None


def create_llm_client_from_env() -> BaseLLMClient:
    """Instantiate the configured LLM client based solely on LLM_PROVIDER in the environment."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    timeout_s = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))

    if provider == "openai":
        return OpenAICompatibleClient(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            model=os.getenv("OPENAI_MODEL", "gemini-3.5-flash-lite").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            timeout_seconds=timeout_s,
            max_retries=max_retries,
        )
    if provider == "ollama":
        return OllamaClient(
            model=os.getenv("OLLAMA_MODEL", "llama3.1").strip(),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            timeout_seconds=max(timeout_s, 120.0),
            max_retries=max_retries,
        )

    raise LLMClientError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected 'openai' or 'ollama'."
    )

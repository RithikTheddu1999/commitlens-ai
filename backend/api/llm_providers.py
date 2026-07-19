"""Provider-independent structured LLM layer."""

from __future__ import annotations

import http.client
import json
import os
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel

from runtime_config import get_app_mode, get_llm_provider

ExecutionMode = Literal["demo", "local", "external"]


class LLMRequest(BaseModel):
    task: str
    prompt: str
    json_schema: dict[str, Any] | None = None
    context: dict[str, Any] | None = None


class LLMResponse(BaseModel):
    provider: str
    model: str
    timestamp: datetime
    execution_mode: ExecutionMode
    content: dict[str, Any]
    confidence: float | None = None
    error: str | None = None
    raw_response: str | None = None


class LLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def generate_structured(self, request: LLMRequest) -> LLMResponse:
        """Return a JSON-compatible structured response with provider metadata."""


def _now() -> datetime:
    return datetime.now(UTC)


def _schema_error(data: dict[str, Any], schema: dict[str, Any] | None) -> str | None:
    if not schema:
        return None
    required = schema.get("required", [])
    for key in required:
        if key not in data:
            return f"missing required JSON field: {key}"
    properties = schema.get("properties", {})
    for key, spec in properties.items():
        if key not in data:
            continue
        expected = spec.get("type")
        value = data[key]
        if expected == "string" and not isinstance(value, str):
            return f"field {key!r} must be a string"
        if expected == "number" and not isinstance(value, (int, float)):
            return f"field {key!r} must be a number"
        if expected == "boolean" and not isinstance(value, bool):
            return f"field {key!r} must be a boolean"
        if expected == "object" and not isinstance(value, dict):
            return f"field {key!r} must be an object"
        if expected == "array" and not isinstance(value, list):
            return f"field {key!r} must be an array"
        enum = spec.get("enum")
        if enum and value not in enum:
            return f"field {key!r} must be one of: {', '.join(map(str, enum))}"
    return None


def _load_demo_fixtures() -> dict[str, Any]:
    fixture_path = Path(__file__).parent / "demo_fixtures" / "llm_responses.json"
    with fixture_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class MockLLMProvider(LLMProvider):
    provider_name = "mock"
    model_name = "demo-fixture-v1"

    def __init__(self, fixtures: dict[str, Any] | None = None):
        self.fixtures = fixtures or _load_demo_fixtures()

    def generate_structured(self, request: LLMRequest) -> LLMResponse:
        prompt = request.prompt.lower()
        selected = self.fixtures.get("default", {})
        for item in self.fixtures.get(request.task, []):
            if item.get("match", "").lower() in prompt:
                selected = item.get("response", selected)
                break

        content = dict(selected)
        confidence = content.get("confidence")
        error = _schema_error(content, request.json_schema)
        if error:
            content = {"error": error}
            confidence = None

        return LLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            timestamp=_now(),
            execution_mode="demo" if get_app_mode() == "demo" else "local",
            content=content,
            confidence=confidence if isinstance(confidence, (int, float)) else None,
            error=error,
        )


class OllamaLLMProvider(LLMProvider):
    provider_name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        connect_timeout: float | None = None,
        response_timeout: float | None = None,
    ):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model_name = model_name or os.getenv("OLLAMA_MODEL") or "llama3.1"
        self.connect_timeout = float(connect_timeout or os.getenv("OLLAMA_CONNECT_TIMEOUT") or 3)
        self.response_timeout = float(response_timeout or os.getenv("OLLAMA_RESPONSE_TIMEOUT") or 30)

    def generate_structured(self, request: LLMRequest) -> LLMResponse:
        payload = {
            "model": self.model_name,
            "prompt": request.prompt,
            "stream": False,
            "format": request.json_schema or "json",
            "options": {"temperature": 0},
        }

        parsed = urlparse(self.base_url)
        if not parsed.hostname:
            raise ValueError(f"Invalid OLLAMA_BASE_URL, missing host: {self.base_url!r}")
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        path_prefix = parsed.path.rstrip("/")
        path = f"{path_prefix}/api/generate" if path_prefix else "/api/generate"
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        try:
            conn = conn_cls(parsed.hostname, parsed.port, timeout=self.connect_timeout)
            conn.request("POST", path, body=body, headers=headers)
            # Raise the socket timeout to the response budget BEFORE reading the
            # response: generation happens during getresponse()/read(), which would
            # otherwise be bounded by the short connect timeout.
            if conn.sock is not None:
                conn.sock.settimeout(self.response_timeout)
            response = conn.getresponse()
            raw_bytes = response.read()
            raw = raw_bytes.decode("utf-8")
            if response.status >= 400:
                raise RuntimeError(f"Ollama HTTP {response.status}: {raw[:500]}")
            outer = json.loads(raw)
            generated = outer.get("response")
            if not isinstance(generated, str):
                raise ValueError("Ollama response did not contain a string 'response' field")
            content = json.loads(generated)
            if not isinstance(content, dict):
                raise ValueError("Ollama generated JSON was not an object")
            schema_error = _schema_error(content, request.json_schema)
            if schema_error:
                raise ValueError(schema_error)
            confidence = content.get("confidence")
            return LLMResponse(
                provider=self.provider_name,
                model=self.model_name,
                timestamp=_now(),
                execution_mode=get_app_mode(),  # type: ignore[arg-type]
                content=content,
                confidence=confidence if isinstance(confidence, (int, float)) else None,
                raw_response=raw,
            )
        except Exception as exc:
            return LLMResponse(
                provider=self.provider_name,
                model=self.model_name,
                timestamp=_now(),
                execution_mode=get_app_mode(),  # type: ignore[arg-type]
                content={
                    "error": (
                        f"Ollama provider failed: {type(exc).__name__}: {exc}. "
                        "No mock fallback was used and no result was fabricated."
                    )
                },
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            try:
                conn.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass


def _groq_api_keys() -> list[str]:
    """All configured Groq keys, in order. Each key has its own per-minute token budget,
    so rotating across GROQ_API_KEY, GROQ_API_KEY1, GROQ_API_KEY2 … multiplies throughput
    and lets a request that hit one key's TPM cap succeed on the next.
    """
    keys: list[str] = []
    for name in ("GROQ_API_KEY", "GROQ_API_KEY1", "GROQ_API_KEY2", "GROQ_API_KEY3"):
        value = (os.getenv(name) or "").strip()
        if value and value not in keys:
            keys.append(value)
    return keys


def _is_rate_limit(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (429, 413):
        return True
    text = str(exc).lower()
    return "rate_limit" in text or "rate limit" in text or "tokens per minute" in text


class ExistingGroqLLMProvider(LLMProvider):
    provider_name = "groq"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile"

    def generate_structured(self, request: LLMRequest) -> LLMResponse:
        try:
            from groq import Groq
        except ImportError as exc:
            return self._error(f"groq package is not installed: {type(exc).__name__}: {exc}")

        keys = _groq_api_keys()
        if not keys:
            return self._error("GROQ_API_KEY is not configured")

        # Retry rate-limit errors, rotating keys each attempt (each key has its own TPM
        # budget) and backing off so a transient per-minute cap does not fail the run.
        max_attempts = max(3, len(keys) * 2)
        last_error = "unknown error"
        for attempt in range(max_attempts):
            api_key = keys[attempt % len(keys)]
            try:
                client = Groq(api_key=api_key)
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "Return only valid JSON matching the requested schema.",
                        },
                        {"role": "user", "content": request.prompt},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content or ""
                content = json.loads(raw)
                if not isinstance(content, dict):
                    raise ValueError("Groq generated JSON was not an object")
                schema_error = _schema_error(content, request.json_schema)
                if schema_error:
                    raise ValueError(schema_error)
                confidence = content.get("confidence")
                return LLMResponse(
                    provider=self.provider_name,
                    model=self.model_name,
                    timestamp=_now(),
                    execution_mode=get_app_mode(),  # type: ignore[arg-type]
                    content=content,
                    confidence=confidence if isinstance(confidence, (int, float)) else None,
                    raw_response=raw,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                # Only rate limits are worth retrying; a schema/parse error will just
                # recur and waste tokens.
                if _is_rate_limit(exc) and attempt < max_attempts - 1:
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    continue
                return self._error(last_error)
        return self._error(last_error)

    def _error(self, message: str) -> LLMResponse:
        return LLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            timestamp=_now(),
            execution_mode=get_app_mode(),  # type: ignore[arg-type]
            content={
                "error": (
                    f"Groq provider failed: {message}. No mock fallback was used "
                    "and no result was fabricated."
                )
            },
            error=message,
        )


def build_provider(name: str) -> LLMProvider:
    """Construct a provider by explicit name, ignoring the demo-mode coercion.

    Use this for user-initiated features (e.g. transcript intake) that should honor
    the configured LLM_PROVIDER regardless of APP_MODE. The fixture-based demo stays
    deterministic because it never calls a provider.
    """
    if name == "ollama":
        return OllamaLLMProvider()
    if name == "groq":
        return ExistingGroqLLMProvider()
    return MockLLMProvider()


def get_llm_provider_instance() -> LLMProvider:
    return build_provider(get_llm_provider())

"""Thread-safe OpenAI-compatible LLM gateway client for DevFlow-benchmark.

Supports 9router (`cx/gpt-6.1-terra` with `reasoning_effort` in
{"none", "low", "medium", "high"}), OpenAI, Gemini OpenAI-compatible endpoints,
DevFlow-parity transport retries (HTTP 408/429/5xx/timeouts with exponential
backoff 0.5s, 1.0s, 2.0s), token cost estimation, and secret-redacted JSONL
telemetry logging.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

import httpx

DEFAULT_MODEL = "cx/gpt-6.1-terra"
DEFAULT_GATEWAY_URL = "http://localhost:20128/v1"
DOCKER_GATEWAY_URL = "http://9router:20128/v1"
_LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "9router", "arena-embed", "arena-api", "host.docker.internal"}
)


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS

VALID_REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})

# USD per 1M tokens: (input_price_per_1m, output_price_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "cx/gpt-6.1-terra": (0.25, 1.00),
    "gpt-6.1-terra": (0.25, 1.00),
    "terra": (0.25, 1.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
}
DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.25, 1.00)

# Secret redaction patterns mirroring DevFlow LogSanitizer (never log keys/tokens)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN\s+[A-Z0-9_-]*\s*PRIVATE\s+KEY-----[\s\S]*?-----END\s+[A-Z0-9_-]*\s*PRIVATE\s+KEY-----",
    re.IGNORECASE,
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?\b")
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic)\s+)\S+")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_URI_CRED_RE = re.compile(
    r"(?i)((?:jdbc:[a-z0-9]+|postgresql|postgres|mysql|mongodb|redis|https?)://)([^/\s:@]*):([^\s@]+)@"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|private[_-]?key)\b"
    r"(\s*[:=]\s*)(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;'\"]+)"
)
_API_KEY_RE = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b"
)
_SENSITIVE_META_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|passwd|authorization|cookie|credential|private[_-]?key)"
)


@dataclass
class LLMCallResult:
    """Normalized outcome of a single LLM chat completion call."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    model: str
    reasoning_effort: str | None = None
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def redact_telemetry_secrets(text: str | None) -> str:
    """Redact credentials, tokens, and API keys before writing logs or telemetry."""
    if not text:
        return ""
    out = _PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    out = _JWT_RE.sub("[REDACTED_JWT]", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED]", out)
    out = _URI_CRED_RE.sub(r"\1\2:[REDACTED]@", out)
    out = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", out)
    out = _API_KEY_RE.sub("[REDACTED]", out)
    return out


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    safe: dict[str, Any] = {}
    for k, v in metadata.items():
        key_str = str(k)
        if _SENSITIVE_META_KEY_RE.search(key_str):
            safe[key_str] = "[REDACTED]"
        elif isinstance(v, str):
            safe[key_str] = redact_telemetry_secrets(v)[:512]
        elif isinstance(v, dict):
            safe[key_str] = _sanitize_metadata(v)
        elif isinstance(v, (int, float, bool)) or v is None:
            safe[key_str] = v
        else:
            safe[key_str] = redact_telemetry_secrets(str(v))[:512]
    return safe


def _is_running_in_docker() -> bool:
    if Path("/.dockerenv").exists():
        return True
    flag = os.getenv("RUNNING_IN_DOCKER", "").strip().lower()
    return flag in {"1", "true", "yes"}


def resolve_gateway_url(
    base_url: str | None = None,
    *,
    env_gateway_url: str | None = None,
    in_docker: bool | None = None,
) -> str:
    """Resolve and normalize the LLM gateway base URL.

    Automatically rewrites `localhost:20128` / `127.0.0.1:20128` -> `http://9router:20128/v1`
    when running inside Docker or when `LLM_GATEWAY_URL` points to `9router`.
    """
    env_url = (
        env_gateway_url
        if env_gateway_url is not None
        else os.getenv("LLM_GATEWAY_URL", "")
    ).strip()
    raw = (base_url or env_url or DEFAULT_GATEWAY_URL).strip()
    docker_active = _is_running_in_docker() if in_docker is None else in_docker

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    port = parsed.port

    if host in {"localhost", "127.0.0.1"} and port == 20128:
        if docker_active or "9router" in env_url.lower():
            if env_url and "9router" in env_url.lower():
                return env_url.rstrip("/")
            path = parsed.path if parsed.path and parsed.path != "/" else "/v1"
            rebuilt = urlunparse(
                (parsed.scheme or "http", "9router:20128", path, "", "", "")
            )
            return rebuilt.rstrip("/")

    return raw.rstrip("/")


def estimate_cost_usd(
    model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate call cost in USD from token counts and published model pricing."""
    key = (model or DEFAULT_MODEL).strip().lower()
    rates = MODEL_PRICING_PER_1M.get(key)
    if rates is None:
        # Try stripping provider prefix (e.g. "openai/gpt-4o-mini" or "cx/gpt-6.1-terra")
        short_key = key.split("/", 1)[-1] if "/" in key else key
        rates = MODEL_PRICING_PER_1M.get(short_key)
    if rates is None:
        for known, known_rates in MODEL_PRICING_PER_1M.items():
            if known in key:
                rates = known_rates
                break
    in_per_1m, out_per_1m = rates or DEFAULT_PRICING_PER_1M
    cost = (max(0, prompt_tokens) * in_per_1m + max(0, completion_tokens) * out_per_1m) / 1_000_000.0
    return round(cost, 8)


def _is_transient_status(status_code: int) -> bool:
    return status_code in (408, 429) or status_code >= 500


def _extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    msg = first.get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {"text", "output_text", None}:
                text_val = block.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return str(content)


class GatewayLLMClient:
    """Thread-safe OpenAI-compatible HTTP client targeting 9router / OpenAI / Gemini."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
        *,
        timeout: float = 90.0,
        max_retries: int = 3,
        initial_backoff_s: float = 0.5,
        backoff_multiplier: float = 2.0,
        telemetry_path: str | Path | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = resolve_gateway_url(base_url)
        self._api_key = (
            api_key
            if api_key is not None
            else (
                os.getenv("LLM_GATEWAY_API_KEY")
                or os.getenv("NINEROUTER_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or "9router-local-key"
            )
        )
        self.default_model = (
            (default_model or "").strip()
            or os.getenv("LLM_DEFAULT_MODEL", "").strip()
            or os.getenv("NINEROUTER_DEFAULT_MODEL", "").strip()
            or DEFAULT_MODEL
        )
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.initial_backoff_s = float(initial_backoff_s)
        self.backoff_multiplier = float(backoff_multiplier)
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self._sleep_fn = sleep_fn
        self._telemetry_lock = threading.Lock()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            trust_env=not _is_local_url(self.base_url),
        )

    def __enter__(self) -> "GatewayLLMClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def resolve_model(self, model: str | None) -> str:
        """Map bare 'terra' or empty model to default_model (`cx/gpt-6.1-terra`)."""
        cleaned = (model or "").strip()
        if not cleaned or cleaned.lower() == "terra":
            return self.default_model
        return cleaned

    def _chat_endpoint(self, base_url_override: str | None = None) -> str:
        url = (
            resolve_gateway_url(base_url_override)
            if base_url_override is not None
            else self.base_url
        )
        if url.endswith("/chat/completions"):
            return url
        return f"{url}/chat/completions"

    def _record_telemetry(
        self,
        result: LLMCallResult,
        metadata: dict[str, Any] | None,
    ) -> None:
        if self.telemetry_path is None:
            return
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": result.model,
            "reasoning_effort": result.reasoning_effort,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": round(result.latency_ms, 2),
            "cost_usd": result.cost_usd,
            "error": redact_telemetry_secrets(result.error) if result.error else None,
            "metadata": _sanitize_metadata(metadata),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._telemetry_lock:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with self.telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        base_url: str | None = None,
    ) -> LLMCallResult:
        """Execute a chat completion request with DevFlow-parity transient retry."""
        resolved_model = self.resolve_model(model)
        normalized_effort: str | None = None
        if reasoning_effort is not None:
            candidate = str(reasoning_effort).strip().lower()
            if candidate not in VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"Invalid reasoning_effort {reasoning_effort!r}; expected one of {sorted(VALID_REASONING_EFFORTS)}"
                )
            normalized_effort = candidate

        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if seed is not None:
            payload["seed"] = int(seed)
        if normalized_effort is not None:
            # Always pass explicitly (9router cx/gpt-6.1-terra accepts none|low|medium|high)
            payload["reasoning_effort"] = normalized_effort
        if response_format is not None:
            payload["response_format"] = response_format

        endpoint = self._chat_endpoint(base_url)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        last_error: str = "Unknown LLM gateway error"

        for attempt in range(self.max_retries):
            try:
                response = self._client.post(endpoint, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"Transport error ({type(exc).__name__}): {redact_telemetry_secrets(str(exc))}"
                if attempt + 1 < self.max_retries:
                    backoff = self.initial_backoff_s * (self.backoff_multiplier ** attempt)
                    self._sleep_fn(backoff)
                    continue
                break

            status = response.status_code
            if _is_transient_status(status):
                body_snippet = redact_telemetry_secrets(response.text[:300])
                last_error = f"Transient HTTP {status}: {body_snippet}"
                if attempt + 1 < self.max_retries:
                    backoff = self.initial_backoff_s * (self.backoff_multiplier ** attempt)
                    self._sleep_fn(backoff)
                    continue
                break

            if status >= 400:
                body_snippet = redact_telemetry_secrets(response.text[:300])
                last_error = f"HTTP {status}: {body_snippet}"
                break

            # HTTP 2xx: parse response JSON
            try:
                data = response.json()
            except ValueError as exc:
                last_error = f"Invalid JSON response: {exc}"
                break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            content = _extract_message_content(data)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            prompt_tokens = int(
                usage.get("prompt_tokens")
                or usage.get("input_tokens")
                or 0
            )
            completion_tokens = int(
                usage.get("completion_tokens")
                or usage.get("output_tokens")
                or 0
            )
            returned_model = str(data.get("model") or resolved_model)
            cost_usd = estimate_cost_usd(returned_model, prompt_tokens, completion_tokens)

            result = LLMCallResult(
                content=content,
                prompt_tokens=max(0, prompt_tokens),
                completion_tokens=max(0, completion_tokens),
                latency_ms=round(elapsed_ms, 2),
                cost_usd=cost_usd,
                model=returned_model,
                reasoning_effort=normalized_effort,
                error=None,
            )
            self._record_telemetry(result, metadata)
            return result

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        failed_result = LLMCallResult(
            content="",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=round(elapsed_ms, 2),
            cost_usd=0.0,
            model=resolved_model,
            reasoning_effort=normalized_effort,
            error=redact_telemetry_secrets(last_error),
        )
        self._record_telemetry(failed_result, metadata)
        return failed_result

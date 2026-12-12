"""Replaceable AI provider adapters for Story Phase 6 content generation."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from story.config import load_dotenv_if_present

load_dotenv_if_present()


class ProviderConfigurationError(RuntimeError):
    """Raised when a requested provider is missing credentials or configuration."""


class ProviderExecutionError(RuntimeError):
    """Raised when an AI provider call fails or returns invalid structured JSON."""


class ProviderRateLimitError(ProviderExecutionError):
    """Raised when a provider returns HTTP 429 or rate-limit exhaustion."""


class ProviderPaymentOrBillingError(ProviderExecutionError):
    """Raised when a provider requires payment or billing activation."""


class ProviderTimeoutError(ProviderExecutionError):
    """Raised when a provider request times out."""


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response from any AI provider adapter."""

    provider: str
    model_name: str
    raw_text: str
    parsed_json: dict[str, Any]
    duration_ms: int
    usage_metadata: dict[str, Any] = field(default_factory=dict)
    model_version: str | None = None
    generation_parameters: dict[str, Any] = field(default_factory=dict)


class AIProviderAdapter(Protocol):
    """Protocol for single-model content generation adapters."""

    provider_name: str
    model_name: str
    is_external: bool

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse: ...


def _classify_http_error(provider_name: str, exc: urllib.error.HTTPError) -> ProviderExecutionError:
    body_snippet = ""
    try:
        raw = exc.read()
        if raw:
            body_snippet = raw.decode("utf-8", errors="replace")[:400].strip()
    except Exception:
        pass
    rl_info = ""
    if getattr(exc, "headers", None):
        relevant = {
            k.lower(): v
            for k, v in exc.headers.items()
            if "ratelimit" in k.lower() or k.lower() == "retry-after"
        }
        if relevant:
            rl_info = f" | headers={json.dumps(relevant)}"

    lowered = f"{exc.reason} {body_snippet}".lower()
    if exc.code == 402 or any(
        kw in lowered for kw in ("payment required", "billing", "insufficient_quota", "insufficient balance", "credit", "paid plan")
    ):
        return ProviderPaymentOrBillingError(
            f"{provider_name} API HTTP {exc.code} (payment/billing required): {exc.reason}"
        )
    if exc.code == 429:
        return ProviderRateLimitError(
            f"{provider_name} API HTTP 429 (rate limit / quota): {exc.reason}{rl_info}"
        )
    detail = f" | {body_snippet}" if body_snippet else ""
    return ProviderExecutionError(f"{provider_name} API HTTP {exc.code}: {exc.reason}{detail}")


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderExecutionError(f"Model did not return valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProviderExecutionError("Model response JSON must be an object.")
    return parsed


class OllamaAdapter:
    """Local Ollama adapter (100% offline, no external data transfer)."""

    provider_name = "ollama"
    is_external = False

    def __init__(
        self,
        model_name: str = "gemma3:latest",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.options = dict(options) if options else {}

    def get_model_digest(self) -> str | None:
        """Query local Ollama /api/show for model digest if available."""
        req = urllib.request.Request(
            f"{self.base_url}/api/show",
            data=json.dumps({"model": self.model_name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                info = json.loads(resp.read().decode("utf-8"))
                return info.get("digest") or (info.get("details") or {}).get("family")
        except Exception:
            return None

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "system": system_prompt,
            "prompt": user_prompt,
            "format": "json",
            "stream": False,
        }
        if self.options:
            payload["options"] = self.options
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise ProviderTimeoutError(f"Local Ollama request timed out after {self.timeout}s: {exc}") from exc
        except urllib.error.HTTPError as exc:
            raise ProviderExecutionError(f"Local Ollama HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderTimeoutError(f"Local Ollama request timed out: {exc}") from exc
            raise ProviderExecutionError(f"Local Ollama request failed: {exc}") from exc

        raw_text = str(body.get("response") or "")
        parsed = _parse_json_object(raw_text)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        usage = {
            "prompt_eval_count": body.get("prompt_eval_count"),
            "eval_count": body.get("eval_count"),
            "load_duration_ms": round(body["load_duration"] / 1_000_000, 2) if body.get("load_duration") else None,
            "total_duration_ms": round(body["total_duration"] / 1_000_000, 2) if body.get("total_duration") else None,
        }
        return ProviderResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            raw_text=raw_text,
            parsed_json=parsed,
            duration_ms=duration_ms,
            usage_metadata=usage,
            model_version=str(body.get("model") or self.model_name),
            generation_parameters=dict(self.options),
        )


class GeminiAdapter:
    """Google Gemini API adapter (requires explicit external-data consent)."""

    provider_name = "gemini"
    is_external = True

    def __init__(self, model_name: str = "gemini-2.5-flash") -> None:
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ProviderConfigurationError("GEMINI_API_KEY or GOOGLE_API_KEY is not configured.")
        t0 = time.perf_counter()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise ProviderTimeoutError(f"Gemini API request timed out: {exc}") from exc
        except urllib.error.HTTPError as exc:
            raise _classify_http_error("Gemini", exc) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderTimeoutError(f"Gemini API request timed out: {exc}") from exc
            raise ProviderExecutionError(f"Gemini API connection failed: {exc}") from exc

        candidates = body.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        raw_text = "".join(str(p.get("text") or "") for p in parts)
        parsed = _parse_json_object(raw_text)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        return ProviderResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            raw_text=raw_text,
            parsed_json=parsed,
            duration_ms=duration_ms,
            usage_metadata=body.get("usageMetadata") or {},
        )


class AnthropicAdapter:
    """Anthropic Claude Messages API adapter (requires explicit external-data consent)."""

    provider_name = "anthropic"
    is_external = True

    def __init__(self, model_name: str = "claude-sonnet-4-20250514") -> None:
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderConfigurationError("ANTHROPIC_API_KEY is not configured.")
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "max_tokens": 1500,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise ProviderTimeoutError(f"Anthropic API request timed out: {exc}") from exc
        except urllib.error.HTTPError as exc:
            raise _classify_http_error("Anthropic", exc) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderTimeoutError(f"Anthropic API request timed out: {exc}") from exc
            raise ProviderExecutionError(f"Anthropic API connection failed: {exc}") from exc

        blocks = body.get("content") or []
        raw_text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict))
        parsed = _parse_json_object(raw_text)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        return ProviderResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            raw_text=raw_text,
            parsed_json=parsed,
            duration_ms=duration_ms,
            usage_metadata=body.get("usage") or {},
        )


class OpenAICompatibleAdapter:
    """OpenAI / Groq chat-completions adapter (requires explicit external-data consent)."""

    is_external = True

    def __init__(
        self,
        *,
        provider_name: str = "openai",
        model_name: str = "gpt-4o-mini",
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        supports_response_format: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 1800,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.supports_response_format = supports_response_format
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ProviderConfigurationError(f"{self.api_key_env} is not configured.")
        t0 = time.perf_counter()

        def _do_post(use_json_mode: bool) -> tuple[int, dict[str, str], dict[str, Any]]:
            payload: dict[str, Any] = {
                "model": self.model_name,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "Story-Benchmark/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=75) as resp:
                rl_headers = {
                    k.lower(): v
                    for k, v in resp.headers.items()
                    if "ratelimit" in k.lower() or k.lower() == "retry-after"
                }
                return resp.status, rl_headers, json.loads(resp.read().decode("utf-8"))

        structured_mode = "json_object" if self.supports_response_format else "prompt_json_no_enforcement"
        try:
            http_status, rl_headers, body = _do_post(self.supports_response_format)
        except TimeoutError as exc:
            raise ProviderTimeoutError(f"{self.provider_name} API request timed out: {exc}") from exc
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and self.supports_response_format:
                structured_mode = "prompt_json_fallback"
                try:
                    http_status, rl_headers, body = _do_post(False)
                except TimeoutError as exc2:
                    raise ProviderTimeoutError(f"{self.provider_name} API request timed out: {exc2}") from exc2
                except urllib.error.HTTPError as exc2:
                    raise _classify_http_error(self.provider_name, exc2) from exc2
                except urllib.error.URLError as exc2:
                    if isinstance(exc2.reason, TimeoutError):
                        raise ProviderTimeoutError(f"{self.provider_name} API request timed out: {exc2}") from exc2
                    raise ProviderExecutionError(f"{self.provider_name} API connection failed: {exc2}") from exc2
            else:
                raise _classify_http_error(self.provider_name, exc) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderTimeoutError(f"{self.provider_name} API request timed out: {exc}") from exc
            raise ProviderExecutionError(f"{self.provider_name} API connection failed: {exc}") from exc

        choices = body.get("choices") or []
        raw_text = str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""
        parsed = _parse_json_object(raw_text)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        usage = dict(body.get("usage") or {})
        usage["http_status"] = http_status
        usage["structured_output_mode"] = structured_mode
        upstream_provider = body.get("provider")
        usage["upstream_provider"] = (
            upstream_provider.strip()
            if isinstance(upstream_provider, str) and upstream_provider.strip()
            else None
        )
        provider_request_id = body.get("id")
        usage["provider_request_id"] = (
            provider_request_id.strip()
            if isinstance(provider_request_id, str) and provider_request_id.strip()
            else None
        )
        if rl_headers:
            usage["ratelimit_headers"] = rl_headers
        return ProviderResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            raw_text=raw_text,
            parsed_json=parsed,
            duration_ms=duration_ms,
            usage_metadata=usage,
        )


class SyntheticMockAdapter:
    """Deterministic local adapter for automated tests and offline synthetic verification."""

    provider_name = "synthetic_mock"
    model_name = "synthetic-v1"
    is_external = False

    def __init__(self, response_override: dict[str, Any] | None = None, should_fail: bool = False) -> None:
        self.response_override = response_override
        self.should_fail = should_fail

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        if self.should_fail:
            raise ProviderExecutionError("Simulated provider failure.")

        if self.response_override is not None:
            raw = json.dumps(self.response_override, ensure_ascii=False)
            return ProviderResponse(
                provider=self.provider_name,
                model_name=self.model_name,
                raw_text=raw,
                parsed_json=dict(self.response_override),
                duration_ms=1,
                usage_metadata={"synthetic": True},
            )

        data = json.loads(user_prompt)
        cand = data["candidate"]
        platform = data["platform"]
        mode = data.get("storytelling_mode") or (data.get("project") or {}).get("storytelling_mode") or "retrospective"
        ev_items = data.get("evidence") or []
        first_ev_id = ev_items[0]["evidence_id"] if ev_items else ""
        date_anchor = (cand.get("start_timestamp") or "")[:10]
        date_prefix = f"On {date_anchor}, " if date_anchor else "In the recorded history, "
        title = cand["title"][:120]

        if platform == "x":
            body = f"{date_prefix}{cand['summary']}"[:260]
        elif platform == "reddit":
            body = (
                f"{date_prefix}{cand['summary']}\n\n"
                f"Evidence tracked from local development transcripts ({len(ev_items)} reference(s))."
            )
        else:
            body = f"{date_prefix}{cand['summary']} ({len(ev_items)} evidence ref(s))."

        parsed = {
            "title_or_hook": title,
            "body_text": body,
            "platform": platform,
            "key_factual_claims": [
                {
                    "claim": cand["summary"],
                    "supporting_evidence_ids": [first_ev_id] if first_ev_id else [],
                }
            ],
            "unsupported_or_uncertain_details": [],
            "narrative_approach": f"{mode} evidence-grounded summary",
            "warnings": [],
        }
        return ProviderResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            raw_text=json.dumps(parsed, ensure_ascii=False),
            parsed_json=parsed,
            duration_ms=2,
            usage_metadata={"synthetic": True},
        )


def get_provider_adapter(provider: str, model_name: str | None = None) -> AIProviderAdapter:
    """Instantiate a configured AIProviderAdapter by name."""
    key = provider.lower().strip()
    if key == "ollama":
        return OllamaAdapter(model_name=model_name or "gemma3:latest")
    if key in {"gemini", "google"}:
        return GeminiAdapter(model_name=model_name or "gemini-3.1-flash-lite")
    if key == "anthropic":
        return AnthropicAdapter(model_name=model_name or "claude-sonnet-4-20250514")
    if key == "openai":
        return OpenAICompatibleAdapter(
            provider_name="openai",
            model_name=model_name or "gpt-4o-mini",
            api_key_env="OPENAI_API_KEY",
            base_url="https://api.openai.com/v1",
        )
    if key == "groq":
        return OpenAICompatibleAdapter(
            provider_name="groq",
            model_name=model_name or "llama-3.3-70b-versatile",
            api_key_env="GROQ_API_KEY",
            base_url="https://api.groq.com/openai/v1",
        )
    if key == "nvidia":
        return OpenAICompatibleAdapter(
            provider_name="nvidia",
            model_name=model_name or "nvidia/nemotron-3.5-lightning-30b-a3b",
            api_key_env="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
        )
    if key == "zai":
        return OpenAICompatibleAdapter(
            provider_name="zai",
            model_name=model_name or "glm-4.7-flash",
            api_key_env="ZAI_API_KEY",
            base_url="https://api.z.ai/api/paas/v4",
        )
    if key == "openrouter":
        chosen = model_name or "google/gemma-4-31b-it:free"
        no_rf = chosen in {
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "nvidia/nemotron-3.5-lightning:free",
        }
        return OpenAICompatibleAdapter(
            provider_name="openrouter",
            model_name=chosen,
            api_key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            supports_response_format=not no_rf,
        )
    if key == "synthetic_mock":
        return SyntheticMockAdapter()
    raise ProviderConfigurationError(f"Unknown AI provider '{provider}'.")

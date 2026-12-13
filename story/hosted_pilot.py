"""Single-attempt transports for Story's two verified free endpoints."""

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256

from story.ai_provider import (
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderPaymentOrBillingError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
    _classify_http_error,
    _parse_json_object,
)


_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_META_MODEL = "meta/muse-ember-1.1:free"
_DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
_FREE_GEMINI_MODELS = frozenset({_DEFAULT_GEMINI_MODEL, "gemini-4-hydrogen"})
_GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class TransientProviderError(ProviderExecutionError):
    """The provider can be retried after a temporary outage."""


class HostedRateLimit(ProviderRateLimitError):
    def __init__(self, retry_seconds: float) -> None:
        super().__init__("The provider's free capacity is temporarily unavailable.")
        self.retry_seconds = retry_seconds


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _send_json(url: str, *, headers: dict, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers}, method="POST",
    )
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=60) as response:
        body = json.load(response)
    if not isinstance(body, dict):
        raise ProviderExecutionError("The provider returned an invalid response.")
    return body


def _schema(user_prompt: str) -> dict:
    properties = {"title": {"type": "string"}, "body": {"type": "string"}}
    if "evidence" in json.loads(user_prompt):
        properties["claims"] = {
            "type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["text", "evidence_ids"],
                "properties": {"text": {"type": "string"},
                               "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            },
        }
    else:
        properties["is_thread"] = {"type": "boolean"}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _rate_delay(error: urllib.error.HTTPError, body: bytes) -> float:
    hints = [60.0]
    header = (error.headers or {}).get("Retry-After", "")
    try:
        hints.append(float(header) if header.isdecimal()
                     else parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        pass
    try:
        for detail in json.loads(body)["error"]["details"]:
            value = detail.get("retryDelay", "")
            if isinstance(value, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?s", value):
                hints.append(float(value[:-1]))
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return max(hints)


class _PilotRoute:
    is_external = True

    def __init__(self, provider: str, model: str, api_key: str, max_requests: int,
                 verified_until: float | None = None) -> None:
        self.provider_name = provider
        self.model_name = model
        self._api_key = api_key
        self.daily_requests = max_requests
        self.max_output_tokens = 3600 if provider == "openrouter" else 1800
        self.verified_until = verified_until
        self.fingerprint = sha256(api_key.encode("utf-8")).hexdigest()

    def verified(self, now: float) -> bool:
        return self.verified_until is None or now < self.verified_until

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        if not self.verified(time.time()):
            raise ProviderConfigurationError("The Free-tier verification has expired.")
        start = time.perf_counter()
        try:
            if self.provider_name == "openrouter":
                raw, text = self._meta(system_prompt, user_prompt)
            else:
                raw, text = self._gemini(system_prompt, user_prompt)
            output = _parse_json_object(text)
        except urllib.error.HTTPError as error:
            raw_error = error.read(8192)
            replay = urllib.error.HTTPError(error.url, error.code, error.reason, error.headers, io.BytesIO(raw_error))
            failure = _classify_http_error(self.provider_name, replay)
            if error.code in {401, 403}:
                raise ProviderConfigurationError("The provider rejected the pilot credentials.") from error
            if isinstance(failure, ProviderPaymentOrBillingError):
                raise failure from error
            if error.code == 429:
                raise HostedRateLimit(_rate_delay(error, raw_error)) from error
            if 500 <= error.code < 600 or error.code == 408:
                raise TransientProviderError("The hosted provider is temporarily unavailable.") from error
            raise failure from error
        except TimeoutError as error:
            raise ProviderTimeoutError("The pilot request timed out.") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise ProviderTimeoutError("The pilot request timed out.") from error
            raise TransientProviderError("The pilot connection failed.") from error
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise ProviderExecutionError("The provider returned an invalid response.") from error
        return ProviderResponse(
            provider=self.provider_name, model_name=self.model_name, raw_text=text, parsed_json=output,
            duration_ms=round((time.perf_counter() - start) * 1000),
            model_version=raw.get("modelVersion") or raw.get("model"),
        )

    def _meta(self, system: str, user: str) -> tuple[dict, str]:
        raw = _send_json(_OPENROUTER_URL, headers={"Authorization": f"Bearer {self._api_key}"}, payload={
            "model": _META_MODEL,
            "provider": {"only": ["meta"], "allow_fallbacks": False,
                         "max_price": {"prompt": 0, "completion": 0, "request": 0}},
            "max_tokens": self.max_output_tokens,
            "reasoning": {"effort": "low"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "story_draft", "strict": True, "schema": _schema(user),
            }},
        })
        if (raw.get("usage") or {}).get("cost") not in (0, "0", "0.0", None):
            raise ProviderPaymentOrBillingError("OpenRouter reported a nonzero cost.")
        if str(raw.get("provider", "")).lower() != "meta":
            raise ProviderConfigurationError("OpenRouter did not confirm the pinned Meta provider.")
        choice = raw["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ProviderExecutionError("The Meta response did not complete.")
        return raw, choice["message"]["content"]

    def _gemini(self, system: str, user: str) -> tuple[dict, str]:
        if self.model_name not in _FREE_GEMINI_MODELS:
            raise ProviderConfigurationError("The requested Gemini model is outside the free pilot.")
        url = f"{_GEMINI_MODELS_URL}/{self.model_name}:generateContent"
        raw = _send_json(url, headers={"x-goog-api-key": self._api_key}, payload={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": self.max_output_tokens,
                                 "thinkingConfig": {"thinkingLevel": "low"}},
        })
        if raw.get("modelVersion") != self.model_name:
            raise ProviderConfigurationError("Google did not confirm the qualified Gemini model.")
        candidate = raw["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise ProviderExecutionError("The Gemini response did not complete.")
        return raw, "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought"))


class HostedPilot:
    """Trusted configuration for projects eligible to opt into hosted generation."""

    def __init__(self, project_id: str | tuple[str, ...], *, openrouter_key: str, gemini_free_key: str,
                 max_requests_per_route: int = 6, gemini_verified_until: float | None = None,
                 gemini_model: str = _DEFAULT_GEMINI_MODEL) -> None:
        now = time.time()
        if gemini_model not in _FREE_GEMINI_MODELS:
            raise ValueError("Select an approved free Gemini model.")
        if gemini_verified_until is None:
            gemini_verified_until = now + 86_400
        if (not project_id or not openrouter_key or not gemini_free_key or not 1 <= max_requests_per_route <= 8
                or not gemini_verified_until <= now + 86_400):
            raise ValueError("A pilot requires a synthetic project, two verified free keys and a small request cap.")
        self.project_ids = (project_id,) if isinstance(project_id, str) else project_id
        self.destinations = (f"openrouter:{_META_MODEL}@meta", f"gemini:{gemini_model}")
        self.routes = (
            _PilotRoute("openrouter", _META_MODEL, openrouter_key, max_requests_per_route),
            _PilotRoute("gemini", gemini_model, gemini_free_key, max_requests_per_route, gemini_verified_until),
        )

    def allows(self, project_id: str) -> bool:
        return project_id in self.project_ids

    @classmethod
    def from_environment(cls) -> "HostedPilot | None":
        projects = tuple(p.strip() for p in os.environ.get("STORY_HOSTED_PROJECTS", "").split(",") if p.strip())
        if not projects:
            return None
        model = os.environ.get("STORY_GEMINI_FREE_MODEL", _DEFAULT_GEMINI_MODEL)
        if model not in _FREE_GEMINI_MODELS:
            raise ValueError("Select an approved free Gemini model.")
        try:
            verified = datetime.fromisoformat(os.environ["STORY_GEMINI_FREE_VERIFIED_UNTIL"])
            now = time.time()
            if verified.utcoffset() is None or verified.timestamp() > now + 86_400:
                raise ValueError
            return cls(projects, openrouter_key=os.environ["OPENROUTER_API_KEY"],
                       gemini_free_key=os.environ["STORY_GEMINI_FREE_API_KEY"],
                       gemini_verified_until=verified.timestamp(), gemini_model=model)
        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError("Hosted startup requires both keys and a timezone-aware billing-disabled Gemini verification.") from error

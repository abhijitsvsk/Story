from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import replace
from typing import Any

import pytest

from story.ai_provider import (
    OpenAICompatibleAdapter,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
    SyntheticMockAdapter,
)
from story.benchmark import (
    BenchmarkTarget,
    parse_duration_or_timestamp_seconds,
    parse_rate_limit_headers,
    run_controlled_tournament_v2,
)
from story.benchmark_dataset import get_benchmark_scenarios, get_candidate_registry
from story.privacy import ExternalConsentError


def _make_fake_urlopen(body_dict: dict[str, Any], headers: dict[str, str] | None = None, status: int = 200):
    raw_bytes = json.dumps(body_dict).encode("utf-8")

    class _FakeResp:
        def __init__(self) -> None:
            self.status = status
            self.headers = headers or {}
            self._buf = io.BytesIO(raw_bytes)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    def _fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
        return _FakeResp()

    return _fake_urlopen


# ---------------------------------------------------------------------------
# Fix 1A: Internal Zero-Cost Eligibility Guard in run_controlled_tournament_v2
# ---------------------------------------------------------------------------


def test_fix1a_rejects_blocked_google_endpoint_before_any_call() -> None:
    calls = 0

    class _CountingAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            nonlocal calls
            calls += 1
            return super().generate(system_prompt, user_prompt)

    reg = get_candidate_registry()
    google_spec = next(s for s in reg if s.provider == "google")
    eligible_spec = next(s for s in reg if s.eligible_for_zero_cost_run)
    sc = get_benchmark_scenarios()[:1]

    with pytest.raises(ExternalConsentError, match="google/gemini-3.1-flash-lite"):
        run_controlled_tournament_v2(
            [
                BenchmarkTarget(spec=eligible_spec, adapter=_CountingAdapter()),
                BenchmarkTarget(spec=google_spec, adapter=_CountingAdapter()),
            ],
            scenarios=sc,
            platforms=("x",),
        )
    assert calls == 0


def test_fix1a_rejects_missing_or_invalid_eligibility_flag() -> None:
    reg = get_candidate_registry()
    eligible_spec = next(s for s in reg if s.eligible_for_zero_cost_run)
    invalid_spec = replace(eligible_spec, eligible_for_zero_cost_run=None)  # type: ignore[arg-type]
    sc = get_benchmark_scenarios()[:1]

    with pytest.raises(ExternalConsentError, match="Ineligible zero-cost endpoint"):
        run_controlled_tournament_v2(
            [BenchmarkTarget(spec=invalid_spec, adapter=SyntheticMockAdapter())],
            scenarios=sc,
            platforms=("x",),
        )


# ---------------------------------------------------------------------------
# Fix 1B/C: Dynamic Rate-Limit Header Parsing & Pacing
# ---------------------------------------------------------------------------


def test_parse_duration_or_timestamp_seconds_variants() -> None:
    assert parse_duration_or_timestamp_seconds("4.5s") == pytest.approx(4.5)
    assert parse_duration_or_timestamp_seconds("1m26.4s") == pytest.approx(86.4)
    assert parse_duration_or_timestamp_seconds("500ms") == pytest.approx(0.5)
    assert parse_duration_or_timestamp_seconds("15") == pytest.approx(15.0)
    assert parse_duration_or_timestamp_seconds("1796464810", now_fn=lambda: 1796464800.0) == pytest.approx(10.0)
    assert parse_duration_or_timestamp_seconds("2026-12-05T10:00:12Z", now_fn=lambda: 1796464800.0) == pytest.approx(12.0)
    assert parse_duration_or_timestamp_seconds("garbage") is None


def test_parse_rate_limit_headers_states() -> None:
    missing = parse_rate_limit_headers(None)
    assert missing["header_status"] == "missing"

    malformed = parse_rate_limit_headers({"x-ratelimit-remaining-tokens": "not-an-int"})
    assert malformed["header_status"] == "malformed"

    verified = parse_rate_limit_headers(
        {
            "X-RateLimit-Remaining-Tokens": "1500",
            "X-RateLimit-Reset-Tokens": "1m26.4s",
            "Retry-After": "12",
        }
    )
    assert verified["header_status"] == "verified"
    assert verified["remaining_tokens"] == 1500
    assert verified["reset_seconds"] == pytest.approx(86.4)
    assert verified["retry_after_seconds"] == pytest.approx(12.0)


def test_fix1b_sufficient_remaining_tokens_does_not_sleep() -> None:
    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run and s.provider == "groq"][:1]
    sc = get_benchmark_scenarios()[:1]
    sleeps: list[float] = []

    class _HeaderAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            resp = super().generate(system_prompt, user_prompt)
            resp.usage_metadata["ratelimit_headers"] = {
                "x-ratelimit-remaining-tokens": "50000",
                "x-ratelimit-reset-tokens": "2.0s",
            }
            return resp

    res = run_controlled_tournament_v2(
        [BenchmarkTarget(spec=reg[0], adapter=_HeaderAdapter())],
        scenarios=sc,
        platforms=("x", "reddit"),
        estimated_tokens_per_request=2000,
        sleep_fn=sleeps.append,
    )
    assert sleeps == []
    assert res["models"][0]["items"][0]["rate_limit_pauses"] == []
    assert res["models"][0]["items"][1]["rate_limit_pauses"] == []
    assert res["models"][0]["items"][0]["rate_limit_header_status"] == "verified"


def test_fix1b_insufficient_remaining_tokens_paces_subsequent_request() -> None:
    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run and s.provider == "groq"][:1]
    sc = get_benchmark_scenarios()[:1]
    now = [1000.0]
    sleeps: list[float] = []

    def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        now[0] += secs

    class _LowTokenAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            resp = super().generate(system_prompt, user_prompt)
            resp.usage_metadata["ratelimit_headers"] = {
                "x-ratelimit-remaining-tokens": "200",
                "x-ratelimit-reset-tokens": "1m26.4s",
            }
            return resp

    res = run_controlled_tournament_v2(
        [BenchmarkTarget(spec=reg[0], adapter=_LowTokenAdapter())],
        scenarios=sc,
        platforms=("x", "reddit"),
        estimated_tokens_per_request=2000,
        sleep_fn=_fake_sleep,
        now_fn=lambda: now[0],
    )
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(86.4)
    pauses_item1 = res["models"][0]["items"][1]["rate_limit_pauses"]
    assert len(pauses_item1) == 1
    assert pauses_item1[0]["wait_seconds"] == pytest.approx(86.4)


def test_fix1b_retry_after_header_paces_next_request_and_providers_stay_independent() -> None:
    reg = get_candidate_registry()
    groq_spec = next(s for s in reg if s.provider == "groq" and s.eligible_for_zero_cost_run)
    nv_spec = next(s for s in reg if s.provider == "nvidia" and s.eligible_for_zero_cost_run)
    sc = get_benchmark_scenarios()[:1]
    sleeps: list[tuple[float]] = []

    class _RetryAfterAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            resp = super().generate(system_prompt, user_prompt)
            resp.usage_metadata["ratelimit_headers"] = {"retry-after": "5"}
            return resp

    res = run_controlled_tournament_v2(
        [
            BenchmarkTarget(spec=groq_spec, adapter=_RetryAfterAdapter()),
            BenchmarkTarget(spec=nv_spec, adapter=SyntheticMockAdapter()),
        ],
        scenarios=sc,
        platforms=("x", "reddit"),
        sleep_fn=lambda s: sleeps.append((s,)),
        now_fn=lambda: 1000.0,
    )
    by_prov = {m["provider"]: m for m in res["models"]}
    assert len(by_prov["groq"]["items"][1]["rate_limit_pauses"]) == 1
    assert by_prov["groq"]["items"][1]["rate_limit_pauses"][0]["wait_seconds"] == pytest.approx(5.0)
    assert by_prov["nvidia"]["items"][0]["rate_limit_pauses"] == []
    assert by_prov["nvidia"]["items"][1]["rate_limit_pauses"] == []
    assert by_prov["nvidia"]["items"][0]["rate_limit_header_status"] == "missing"
    assert sleeps == [(5.0,)]


def test_fix1b_http_429_does_not_unlimited_retry() -> None:
    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run][:1]
    sc = get_benchmark_scenarios()[:1]
    attempts = 0

    class _429Adapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            nonlocal attempts
            attempts += 1
            raise ProviderRateLimitError("HTTP 429 rate limited")

    res = run_controlled_tournament_v2(
        [BenchmarkTarget(spec=reg[0], adapter=_429Adapter())],
        scenarios=sc,
        platforms=("x",),
        max_retries=3,
    )
    assert attempts == 1
    item = res["models"][0]["items"][0]
    assert item["status"] == "RATE_LIMITED"
    assert item["retries_used"] == 0


def test_fix1b_timeout_respects_bounded_max_retries() -> None:
    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run][:1]
    sc = get_benchmark_scenarios()[:1]
    attempts = 0

    class _TimeoutAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
            nonlocal attempts
            attempts += 1
            raise ProviderTimeoutError("timeout")

    res = run_controlled_tournament_v2(
        [BenchmarkTarget(spec=reg[0], adapter=_TimeoutAdapter())],
        scenarios=sc,
        platforms=("x",),
        max_retries=1,
    )
    assert attempts == 2
    item = res["models"][0]["items"][0]
    assert item["status"] == "FAILED"
    assert item["retries_used"] == 1


# ---------------------------------------------------------------------------
# Fix 2: OpenAICompatibleAdapter upstream_provider & provider_request_id
# ---------------------------------------------------------------------------


def _sample_chat_body(**extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "choices": [{"message": {"content": '{"draft":"ok","key_factual_claims":[],"unsupported_or_uncertain_details":[],"warnings":[]}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }
    body.update(extra)
    return body


def test_fix2_openrouter_both_provider_and_id_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SYNTHETIC_API_KEY", "synthetic-key")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _make_fake_urlopen(_sample_chat_body(provider="DeepInfra", id="gen-1733-abc")),
    )
    adapter = OpenAICompatibleAdapter(
        provider_name="openrouter",
        model_name="nvidia/nemotron-3-super-120b-a12b:free",
        api_key_env="TEST_SYNTHETIC_API_KEY",
        base_url="https://openrouter.ai/api/v1",
    )
    resp = adapter.generate("sys", "usr")
    assert resp.usage_metadata["upstream_provider"] == "DeepInfra"
    assert resp.usage_metadata["provider_request_id"] == "gen-1733-abc"
    assert resp.usage_metadata["upstream_provider"] != "openrouter"


def test_fix2_openrouter_provider_only_or_id_only_or_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SYNTHETIC_API_KEY", "synthetic-key")
    adapter = OpenAICompatibleAdapter(
        provider_name="openrouter",
        model_name="nvidia/nemotron-3-super-120b-a12b:free",
        api_key_env="TEST_SYNTHETIC_API_KEY",
        base_url="https://openrouter.ai/api/v1",
    )

    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(_sample_chat_body(provider="Together")))
    r1 = adapter.generate("sys", "usr")
    assert r1.usage_metadata["upstream_provider"] == "Together"
    assert r1.usage_metadata["provider_request_id"] is None

    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(_sample_chat_body(id="gen-only-id")))
    r2 = adapter.generate("sys", "usr")
    assert r2.usage_metadata["upstream_provider"] is None
    assert r2.usage_metadata["provider_request_id"] == "gen-only-id"

    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(_sample_chat_body()))
    r3 = adapter.generate("sys", "usr")
    assert r3.usage_metadata["upstream_provider"] is None
    assert r3.usage_metadata["provider_request_id"] is None


def test_fix2_nvidia_direct_and_groq_and_tournament_serialization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SYNTHETIC_API_KEY", "synthetic-key")
    reg = get_candidate_registry()
    nv_spec = next(s for s in reg if s.provider == "nvidia" and s.eligible_for_zero_cost_run)
    groq_spec = next(s for s in reg if s.provider == "groq" and s.eligible_for_zero_cost_run)
    or_spec = next(s for s in reg if s.provider == "openrouter" and s.eligible_for_zero_cost_run)
    sc = get_benchmark_scenarios()[:1]

    nv_adapter = OpenAICompatibleAdapter(
        provider_name="nvidia",
        model_name=nv_spec.model_identifier,
        api_key_env="TEST_SYNTHETIC_API_KEY",
        base_url=nv_spec.endpoint_url,
    )
    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(_sample_chat_body(id="nv-req-001")))
    nv_resp = nv_adapter.generate("sys", "usr")
    assert nv_resp.usage_metadata["upstream_provider"] is None
    assert nv_resp.usage_metadata["provider_request_id"] == "nv-req-001"

    groq_adapter = OpenAICompatibleAdapter(
        provider_name="groq",
        model_name=groq_spec.model_identifier,
        api_key_env="TEST_SYNTHETIC_API_KEY",
        base_url=groq_spec.endpoint_url,
    )
    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(_sample_chat_body(id="chatcmpl-groq-1")))
    groq_resp = groq_adapter.generate("sys", "usr")
    assert groq_resp.usage_metadata["upstream_provider"] is None
    assert groq_resp.usage_metadata["provider_request_id"] == "chatcmpl-groq-1"

    # Tournament serialization compatibility with OpenRouter mocked response
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _make_fake_urlopen(
            _sample_chat_body(provider="Chutes", id="gen-or-999"),
            headers={"x-ratelimit-remaining-tokens": "9000", "x-ratelimit-reset-tokens": "1s"},
        ),
    )
    or_adapter = OpenAICompatibleAdapter(
        provider_name="openrouter",
        model_name=or_spec.model_identifier,
        api_key_env="TEST_SYNTHETIC_API_KEY",
        base_url=or_spec.endpoint_url,
    )
    res = run_controlled_tournament_v2(
        [BenchmarkTarget(spec=or_spec, adapter=or_adapter, external_consent_granted=True)],
        scenarios=sc,
        platforms=("x",),
    )
    dumped = json.dumps(res)
    reloaded = json.loads(dumped)
    item = reloaded["models"][0]["items"][0]
    assert item["upstream_provider"] == "Chutes"
    assert item["provider_request_id"] == "gen-or-999"
    assert item["rate_limit_header_status"] == "verified"

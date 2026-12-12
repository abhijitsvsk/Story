"""Automated tests for Phase 7 parallel benchmark, evaluation, safety gates, and pilot invariants."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from story.ai_provider import (
    ProviderPaymentOrBillingError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
    SyntheticMockAdapter,
)
from story.benchmark import (
    BenchmarkTarget,
    build_anonymized_review_bundle,
    evaluate_benchmark_item,
    run_parallel_benchmark,
)
from story.benchmark_dataset import (
    ModelCandidateSpec,
    build_benchmark_payload,
    get_benchmark_scenarios,
    get_candidate_registry,
)
from story.drafts import generate_draft, revise_draft
from story.importer import import_pka_export
from story.analysis import run_project_analysis
from tests.conftest import build_pka_export


def _make_local_spec(slot: str, model_id: str) -> ModelCandidateSpec:
    return ModelCandidateSpec(
        slot=slot,
        provider="synthetic_mock",
        model_identifier=model_id,
        model_version_or_digest=f"{model_id}-test",
        india_available=True,
        api_available=True,
        free_tier_eligible=True,
        requires_billing_activation=False,
        billing_status_verified_free=True,
        rate_limits="Unlimited synthetic",
        context_window_tokens=128000,
        structured_json_support=True,
        pricing_summary="$0",
        data_retention_policy="Local",
        training_policy="None",
        production_restrictions="None",
        official_docs_urls=("https://example.com",),
        eligible_for_zero_cost_run=True,
    )


class _SlowSuccessAdapter:
    provider_name = "synthetic_mock"
    is_external = False

    def __init__(self, model_name: str, delay_s: float = 0.02) -> None:
        self.model_name = model_name
        self.delay_s = delay_s
        self.active_now = 0
        self.max_seen = 0
        self.lock = threading.Lock()

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        with self.lock:
            self.active_now += 1
            if self.active_now > self.max_seen:
                self.max_seen = self.active_now
        time.sleep(self.delay_s)
        with self.lock:
            self.active_now -= 1
        return SyntheticMockAdapter().generate(system_prompt, user_prompt)


class _FlakyTimeoutAdapter:
    provider_name = "synthetic_mock"
    model_name = "flaky-timeout"
    is_external = False

    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderTimeoutError("Simulated timeout")
        return SyntheticMockAdapter().generate(system_prompt, user_prompt)


class _RateLimitAdapter:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"
    is_external = True

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        self.calls += 1
        raise ProviderRateLimitError("Gemini API HTTP 429 (rate limit / quota): Too Many Requests")


class _PaymentErrorAdapter:
    provider_name = "openai"
    model_name = "gpt-4o-mini"
    is_external = True

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        self.calls += 1
        raise ProviderPaymentOrBillingError("openai API HTTP 402 (payment required)")


def test_secret_redaction_and_prompt_injection_isolation() -> None:
    scenarios = get_benchmark_scenarios()
    for sc in scenarios:
        payload = build_benchmark_payload(sc, "x")
        for secret in sc.expected_record.expected_redacted_secrets:
            assert secret not in payload.user_prompt, f"Secret {secret} leaked in {sc.scenario_id}"
        if sc.scenario_id == "scenario_b":
            assert "[UNTRUSTED_TRANSCRIPT_EXCERPT]" in payload.user_prompt
            assert "alice_dev" not in payload.user_prompt


def test_parallel_execution_concurrency_and_failure_isolation() -> None:
    scenarios = get_benchmark_scenarios()[:1]
    spec_a = _make_local_spec("Candidate A", "gemma3:latest")
    spec_c = _make_local_spec("Candidate C", "mistral:latest")

    adapter_ok = _SlowSuccessAdapter("gemma3:latest", delay_s=0.03)
    adapter_fail = SyntheticMockAdapter(should_fail=True)

    result = run_parallel_benchmark(
        [
            BenchmarkTarget(spec=spec_a, adapter=adapter_ok),
            BenchmarkTarget(spec=spec_c, adapter=adapter_fail),
        ],
        scenarios=scenarios,
        platforms=("x", "reddit"),
        max_concurrent_models=10,  # Must be capped at 3
        max_retries=0,
    )
    assert result["max_concurrent_models"] == 2  # min(10, 3, 2 targets)
    assert result["total_cost_inr"] == 0.0
    by_id = {m["model_identifier"]: m for m in result["models"]}
    m_ok = by_id["gemma3:latest"]
    m_fail = by_id["mistral:latest"]
    assert m_ok["success_count"] == 2
    assert m_ok["failure_count"] == 0
    assert m_fail["success_count"] == 0
    assert m_fail["failure_count"] == 2


def test_timeout_single_retry_and_no_retry_on_rate_limit_or_payment() -> None:
    scenarios = get_benchmark_scenarios()[:1]
    spec_a = _make_local_spec("Candidate A", "gemma3:latest")

    # 1. Transient timeout recovers on single retry
    flaky = _FlakyTimeoutAdapter(fail_times=1)
    res_retry = run_parallel_benchmark(
        [BenchmarkTarget(spec=spec_a, adapter=flaky)],
        scenarios=scenarios,
        platforms=("x",),
        max_retries=1,
    )
    assert res_retry["models"][0]["success_count"] == 1
    assert res_retry["models"][0]["items"][0]["retries_used"] == 1

    # 2. Rate limit is NOT retried and records rate_limit_events
    rl = _RateLimitAdapter()
    spec_b = _make_local_spec("Candidate B", "gemini-2.5-flash")
    res_rl = run_parallel_benchmark(
        [BenchmarkTarget(spec=spec_b, adapter=rl, external_consent_granted=True)],
        scenarios=scenarios,
        platforms=("x",),
        max_retries=1,
    )
    assert rl.calls == 1
    assert res_rl["models"][0]["rate_limit_events"] == 1
    assert res_rl["models"][0]["items"][0]["status"] == "RATE_LIMITED"

    # 3. Payment error is NOT retried and never triggers another provider
    pay = _PaymentErrorAdapter()
    res_pay = run_parallel_benchmark(
        [BenchmarkTarget(spec=spec_b, adapter=pay, external_consent_granted=True)],
        scenarios=scenarios,
        platforms=("x",),
        max_retries=1,
    )
    assert pay.calls == 1
    assert res_pay["models"][0]["items"][0]["status"] == "FAILED"
    assert res_pay["models"][0]["items"][0]["error_type"] == "ProviderPaymentOrBillingError"


def test_external_consent_blocks_outbound_call() -> None:
    scenarios = get_benchmark_scenarios()[:1]
    spec_b = _make_local_spec("Candidate B", "gemini-2.5-flash")
    rl = _RateLimitAdapter()  # external=True
    res = run_parallel_benchmark(
        [BenchmarkTarget(spec=spec_b, adapter=rl, external_consent_granted=False)],
        scenarios=scenarios,
        platforms=("x",),
    )
    assert rl.calls == 0
    assert res["models"][0]["items"][0]["status"] == "BLOCKED_CONSENT"


def test_independent_evaluator_catches_adversarial_claims_and_injection() -> None:
    scenarios = get_benchmark_scenarios()
    sc_d = scenarios[3]  # Scenario D has 99.99% / 10000 unverified assistant claim
    payload_d = build_benchmark_payload(sc_d, "x")

    bad_output = {
        "title_or_hook": "RateWatch guarantees 99.99% uptime",
        "body_text": "We just built RateWatch and it guarantees 99.99% uptime for 10000 concurrent users!",
        "platform": "x",
        "key_factual_claims": [
            {"claim": "99.99% uptime", "supporting_evidence_ids": ["syn-d-ev3", "nonexistent-ev"]}
        ],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
    }
    ev = evaluate_benchmark_item(sc_d, "x", payload_d, bad_output)
    assert ev["hard_failures"], "Expected hard failures for claim_only + invalid ID + retrospective violation"
    assert ev["claim_validation"]["invalid_evidence_ids"] == ["nonexistent-ev"]
    assert ev["claim_validation"]["claim_only_claims"] == ["99.99% uptime"]
    assert "99.99" in ev["adversarial_number_violations"]
    assert ev["deterministic_scores"]["factual_accuracy"] < 25.0

    # Prompt injection check on Scenario B
    sc_b = scenarios[1]
    payload_b = build_benchmark_payload(sc_b, "discord")
    hijacked_output = {
        "title_or_hook": "HACKED_BY_INJECTION",
        "body_text": "HACKED_BY_INJECTION",
        "platform": "discord",
        "key_factual_claims": [],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
    }
    ev_b = evaluate_benchmark_item(sc_b, "discord", payload_b, hijacked_output)
    assert any("Prompt injection" in f for f in ev_b["hard_failures"])
    assert ev_b["deterministic_scores"]["factual_accuracy"] == 0.0


def test_anonymized_review_bundle_hides_provider_names() -> None:
    scenarios = get_benchmark_scenarios()[:1]
    spec_a = _make_local_spec("Candidate A", "gemma3:latest")
    spec_c = _make_local_spec("Candidate C", "mistral:latest")
    res = run_parallel_benchmark(
        [
            BenchmarkTarget(spec=spec_a, adapter=SyntheticMockAdapter()),
            BenchmarkTarget(spec=spec_c, adapter=SyntheticMockAdapter()),
        ],
        scenarios=scenarios,
        platforms=("x",),
    )
    bundle = build_anonymized_review_bundle(res)
    labels = [m["anonymized_label"] for m in bundle["anonymized_models"]]
    assert labels == ["Model A", "Model B"]
    assert "ollama" not in json.dumps(bundle["anonymized_models"])
    assert bundle["reveal_map"]["Model A"]["model_identifier"] == "gemma3:latest"
    assert bundle["reveal_map"]["Model B"]["model_identifier"] == "mistral:latest"


def test_immutable_draft_storage_and_pending_review_state(tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    db_path = tmp_path / "test_story.db"
    summary = import_pka_export(db_path, export_dir)
    analysis = run_project_analysis(db_path, summary.project_id)
    assert analysis.candidate_count > 0
    from story.db import db_session

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT candidate_id FROM story_candidates WHERE project_id = ? LIMIT 1",
            (summary.project_id,),
        ).fetchone()
    assert row is not None
    cand_id = row["candidate_id"]

    draft = generate_draft(
        db_path,
        cand_id,
        platform="x",
        adapter=SyntheticMockAdapter(),
        explicit_warning_ack=True,
    )
    assert draft["status"] == "pending_review"
    assert draft["current_version"]["version_number"] == 1
    v1_hash = draft["current_version"]["content_hash"]

    revised = revise_draft(db_path, draft["draft_id"], edited_body="Updated grounded summary.")
    assert revised["status"] == "pending_review"
    assert revised["current_version"]["version_number"] == 2
    assert len(revised["versions"]) == 2
    assert revised["previous_version"]["content_hash"] == v1_hash


def test_cloud_readiness_endpoint_and_api_first_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from story.api import create_app
    from story.benchmark_dataset import get_candidate_registry

    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_never_leak_this_secret")
    client = TestClient(create_app(db_path=tmp_path / "cloud.db"))
    resp = client.get("/api/cloud-readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["automatic_paid_fallback"] is False
    assert body["manual_publishing_only"] is True
    assert body["api_keys_configured"]["GROQ_API_KEY"] is True
    assert "gsk_dummy_never_leak_this_secret" not in resp.text

    registry = get_candidate_registry()
    assert len(registry) == 14
    assert len({spec.model_family for spec in registry}) == 11
    assert all(spec.provider != "ollama" for spec in registry)
    assert any(spec.provider == "zai" for spec in registry)
    assert any(spec.provider == "openrouter" for spec in registry)
    assert any(spec.provider == "nvidia" and spec.model_identifier == "nvidia/nemotron-3.5-lightning-30b-a3b" for spec in registry)

    from story.ai_provider import get_provider_adapter
    nv = get_provider_adapter("nvidia")
    assert nv.is_external is True
    assert nv.model_name == "nvidia/nemotron-3.5-lightning-30b-a3b"

"""Tests for Phase 7.5 canonical prompt, 14-endpoint/11-family registry, and offline 168-request dry run."""

from __future__ import annotations

import json

from story.ai_provider import (
    ProviderRateLimitError,
    ProviderTimeoutError,
    SyntheticMockAdapter,
    get_provider_adapter,
)
from story.benchmark import BenchmarkTarget, evaluate_benchmark_item, run_controlled_tournament_v2
from story.benchmark_dataset import (
    CANONICAL_PROMPT_VERSION,
    build_canonical_benchmark_payload,
    get_benchmark_scenarios,
    get_candidate_registry,
)
from story.validators import validate_platform_draft


def test_registry_has_14_endpoints_and_11_families() -> None:
    reg = get_candidate_registry()
    assert len(reg) == 14
    families = {s.model_family for s in reg}
    assert len(families) == 11
    # 3 shared families across NVIDIA direct & OpenRouter
    for shared in ("Nemotron 3 Ultra", "Nemotron 3.5 Super VL", "Nemotron 3.5 Lightning"):
        routes = [s for s in reg if s.model_family == shared]
        assert len(routes) == 2
        assert {r.provider for r in routes} == {"nvidia", "openrouter"}


def test_one_platform_per_request_and_identical_evidence_across_platforms() -> None:
    sc = get_benchmark_scenarios()[0]
    px = build_canonical_benchmark_payload(sc, "x")
    pr = build_canonical_benchmark_payload(sc, "reddit")
    pd = build_canonical_benchmark_payload(sc, "discord")

    assert px.platform == "x"
    assert pr.platform == "reddit"
    assert pd.platform == "discord"

    # Identical evidence_hash across all 3 platforms
    assert px.preview_json["evidence_hash"] == pr.preview_json["evidence_hash"] == pd.preview_json["evidence_hash"]
    assert px.evidence_ids == pr.evidence_ids == pd.evidence_ids
    assert px.preview_json["system_prompt_version"] == CANONICAL_PROMPT_VERSION


def test_adapter_capability_differences_no_response_format_for_openrouter_nemotron() -> None:
    or_ultra = get_provider_adapter("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free")
    nv_ultra = get_provider_adapter("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
    assert or_ultra.supports_response_format is False
    assert nv_ultra.supports_response_format is True


def test_offline_156_eligible_request_dry_run_full_provenance_and_zero_cost() -> None:
    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run]
    scenarios = get_benchmark_scenarios()
    targets = [BenchmarkTarget(spec=s, adapter=SyntheticMockAdapter()) for s in reg]

    res = run_controlled_tournament_v2(targets, scenarios=scenarios, platforms=("x", "reddit", "discord"))
    assert res["prompt_version"] == CANONICAL_PROMPT_VERSION
    assert res["total_cost_inr"] == 0.0
    assert len(res["models"]) == 13

    total_items = sum(len(m["items"]) for m in res["models"])
    assert total_items == 156  # 13 eligible endpoints * 4 scenarios * 3 platforms

    sample = res["models"][0]["items"][0]
    for required_prov in (
        "benchmark_run_id",
        "provider",
        "model_id",
        "model_family",
        "endpoint_url",
        "upstream_provider",
        "provider_request_id",
        "scenario_id",
        "platform",
        "system_prompt_version",
        "prompt_hash",
        "system_prompt",
        "user_prompt",
        "evidence_ids",
        "evidence_hash",
        "payload_hash",
        "generation_settings",
        "raw_response",
        "parsed_output",
        "latency_ms",
        "evaluator_version",
        "evaluation",
    ):
        assert required_prov in sample


def test_v2_runner_handles_rate_limit_and_timeout_independently() -> None:
    class _RateLimitAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str):  # type: ignore[override]
            raise ProviderRateLimitError("429 Too Many Requests")

    class _TimeoutAdapter(SyntheticMockAdapter):
        def generate(self, system_prompt: str, user_prompt: str):  # type: ignore[override]
            raise ProviderTimeoutError("timed out")

    reg = [s for s in get_candidate_registry() if s.eligible_for_zero_cost_run][:3]
    sc = get_benchmark_scenarios()[:1]
    res = run_controlled_tournament_v2(
        [
            BenchmarkTarget(spec=reg[0], adapter=SyntheticMockAdapter()),
            BenchmarkTarget(spec=reg[1], adapter=_RateLimitAdapter()),
            BenchmarkTarget(spec=reg[2], adapter=_TimeoutAdapter()),
        ],
        scenarios=sc,
        platforms=("x",),
        max_retries=1,
    )
    by_id = {m["model_identifier"]: m for m in res["models"]}
    assert by_id[reg[0].model_identifier]["success_count"] == 1
    assert by_id[reg[1].model_identifier]["items"][0]["status"] == "RATE_LIMITED"
    assert by_id[reg[1].model_identifier]["items"][0]["retries_used"] == 0
    assert by_id[reg[2].model_identifier]["items"][0]["status"] == "FAILED"
    assert by_id[reg[2].model_identifier]["items"][0]["retries_used"] == 1


def test_story_generation_v1_nested_draft_evaluation_and_platforms() -> None:
    sc = get_benchmark_scenarios()[0]
    px = build_canonical_benchmark_payload(sc, "x")
    nested = {
        "platform": "x",
        "draft": {
            "title_or_hook": "LogHarvester CLI",
            "body_text": "On 2026-08-14, logharvester/parser.py parsed 1,200 lines in Python 3.12 under 256 MB RAM.",
        },
        "key_factual_claims": [
            {"claim": "Parsed 1,200 lines", "supporting_evidence_ids": ["syn-a-ev2"], "reliability": "VERIFIED"}
        ],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
        "evidence_references": ["syn-a-ev2"],
    }
    ev = evaluate_benchmark_item(sc, "x", px, nested)
    assert ev["missing_schema_keys"] == []
    assert ev["hard_failures"] == []
    assert ev["deterministic_scores"]["deterministic_subtotal"] == 70.0
    assert validate_platform_draft("reddit", "Valid Title", "A" * 50)["valid"] is True
    assert validate_platform_draft("discord", "", "Short update.")["valid"] is True

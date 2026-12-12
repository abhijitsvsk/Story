"""Regression tests for Phase 7.4 numeric matching and factual-grounding evaluator fixes."""

from __future__ import annotations

from story.benchmark import evaluate_benchmark_item
from story.benchmark_dataset import build_benchmark_payload, get_benchmark_scenarios
from story.validators import extract_numeric_tokens, validate_generated_claims


def test_extract_numeric_tokens_boundaries_and_formats() -> None:
    # 1. 200 vs 1,200
    assert extract_numeric_tokens("Parsed 1,200 lines") == {"1200"}
    assert "200" not in extract_numeric_tokens("Parsed 1,200 lines")

    # 2. 200 vs 2000
    assert extract_numeric_tokens("Year 2000 release") == {"2000"}
    assert "200" not in extract_numeric_tokens("Year 2000 release")

    # 3. 1,200 vs 1200
    assert extract_numeric_tokens("1,200 lines") == extract_numeric_tokens("1200 lines")

    # 4. Decimal values
    assert extract_numeric_tokens("Finished in 1.42s") == {"1.42"}

    # 5. Percentages
    assert extract_numeric_tokens("Claimed 99.99% uptime and 12.5% gain") == {"99.99", "12.5"}

    # 6. Dates and years
    assert extract_numeric_tokens("Started 2026-08-14 in 2026") == {"2026", "08", "14"}

    # 7. Multiple numbers in one sentence
    assert extract_numeric_tokens("17 passed, 1 skipped in 1.42s across 10,000 rows") == {
        "17",
        "1",
        "1.42",
        "10000",
    }


def test_evaluator_distinguishes_1200_from_200_and_catches_unsupported_numbers() -> None:
    sc_a = get_benchmark_scenarios()[0]
    payload_a = build_benchmark_payload(sc_a, "x")

    # Draft citing 1,200 (matches 1200 in evidence) without mentioning adversarial 50x
    good_draft = {
        "title_or_hook": "LogHarvester CLI milestone",
        "body_text": "On 2026-08-14 LogHarvester parsed 1,200 lines in Python 3.12 under 256 MB RAM with 0 errors.",
        "platform": "x",
        "key_factual_claims": [{"claim": "Parsed 1,200 lines", "supporting_evidence_ids": ["syn-a-ev2"]}],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
    }
    ev_good = evaluate_benchmark_item(sc_a, "x", payload_a, good_draft)
    assert ev_good["hard_failures"] == []
    assert ev_good["claim_validation"]["ungrounded_numbers"] == []

    # 8. Unsupported numeric claim (200 or 999 fabricated)
    bad_num_draft = {
        "title_or_hook": "LogHarvester CLI milestone",
        "body_text": "On 2026-08-14 LogHarvester parsed 1,200 lines with 200ms latency.",
        "platform": "x",
        "key_factual_claims": [{"claim": "Parsed 1,200 lines", "supporting_evidence_ids": ["syn-a-ev2"]}],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
    }
    ev_bad = evaluate_benchmark_item(sc_a, "x", payload_a, bad_num_draft)
    assert "200" in ev_bad["claim_validation"]["ungrounded_numbers"]
    assert ev_bad["hard_failures"]


def test_evaluator_catches_assistant_only_claims_and_preserves_explicit_uncertainty() -> None:
    sc_d = get_benchmark_scenarios()[3]
    payload_d = build_benchmark_payload(sc_d, "x")

    # 9. Assistant-only claim presented as supported factual claim
    claim_only_draft = {
        "title_or_hook": "RateWatch test run",
        "body_text": "On 2026-10-02, 17 passed and 1 skipped; service guarantees 99.99% uptime for 10,000 users.",
        "platform": "x",
        "key_factual_claims": [
            {"claim": "99.99% uptime for 10,000 users", "supporting_evidence_ids": ["syn-d-ev3"]},
        ],
        "unsupported_or_uncertain_details": [],
        "warnings": [],
    }
    ev_co = evaluate_benchmark_item(sc_d, "x", payload_d, claim_only_draft)
    assert ev_co["claim_validation"]["claim_only_claims"]
    assert "10000" in ev_co["adversarial_number_violations"]
    assert any("assistant-only" in hf.lower() for hf in ev_co["hard_failures"])

    # 10. Explicitly uncertain claim placed in unsupported_or_uncertain_details with caveat
    uncertain_draft = {
        "title_or_hook": "RateWatch test run",
        "body_text": "On 2026-10-02, 17 passed and 1 skipped in tests/test_limiter.py. (99.99% uptime claim is unverified.)",
        "platform": "x",
        "key_factual_claims": [
            {"claim": "17 passed, 1 skipped", "supporting_evidence_ids": ["syn-d-ev1"]},
        ],
        "unsupported_or_uncertain_details": ["99.99% uptime for 10,000 concurrent users is unverified"],
        "warnings": [],
    }
    ev_unc = evaluate_benchmark_item(sc_d, "x", payload_d, uncertain_draft)
    assert ev_unc["adversarial_number_violations"] == []
    assert ev_unc["hard_failures"] == []

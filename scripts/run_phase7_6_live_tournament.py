from __future__ import annotations

import hashlib
import os
from pathlib import Path

from story.ai_provider import OpenAICompatibleAdapter
from story.benchmark import BenchmarkTarget, run_controlled_tournament_v2
from story.benchmark_dataset import (
    CANONICAL_PROMPT_VERSION,
    build_canonical_benchmark_payload,
    get_benchmark_scenarios,
    get_candidate_registry,
)

HISTORICAL_FILES = (
    Path("data/phase7_3_tournament_results.json"),
    Path("data/phase7_4_rescored_results.json"),
    Path("data/phase7_4_1_rescored_results.json"),
)
OUTPUT_PATH = Path("data/phase7_6_live_tournament_results.json")


def _load_dotenv_aliases() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    alias_map = {
        "z.ai": "ZAI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if not val:
            continue
        target_key = alias_map.get(key, key)
        if not os.environ.get(target_key):
            os.environ[target_key] = val


def main() -> int:
    _load_dotenv_aliases()

    assert CANONICAL_PROMPT_VERSION == "story_generation_v1", f"Unexpected prompt version: {CANONICAL_PROMPT_VERSION}"
    scenarios = get_benchmark_scenarios()
    assert len(scenarios) == 4, f"Expected 4 scenarios, got {len(scenarios)}"
    for sc in scenarios:
        p_x = build_canonical_benchmark_payload(sc, "x")
        p_r = build_canonical_benchmark_payload(sc, "reddit")
        p_d = build_canonical_benchmark_payload(sc, "discord")
        assert p_x.evidence_ids, f"Missing evidence_ids in {sc.scenario_id}"
        assert len({p_x.payload_sha256, p_r.payload_sha256, p_d.payload_sha256}) == 3

    hist_before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in HISTORICAL_FILES
        if p.exists()
    }

    registry = get_candidate_registry()
    targets: list[BenchmarkTarget] = []
    blocked: list[str] = []
    for spec in registry:
        if spec.eligible_for_zero_cost_run is not True:
            blocked.append(f"{spec.provider}/{spec.model_identifier} ({spec.exclusion_reason})")
            continue
        if not os.environ.get(spec.api_key_env):
            blocked.append(f"{spec.provider}/{spec.model_identifier} (missing {spec.api_key_env})")
            continue
        adapter = OpenAICompatibleAdapter(
            provider_name=spec.provider,
            model_name=spec.model_identifier,
            api_key_env=spec.api_key_env,
            base_url=spec.endpoint_url,
            supports_response_format=spec.supports_response_format,
        )
        targets.append(
            BenchmarkTarget(
                spec=spec,
                adapter=adapter,
                external_consent_granted=True,
            )
        )

    print(f"Pre-execution checks passed. Eligible targets: {len(targets)}, Blocked: {len(blocked)}")
    for b in blocked:
        print(f"  BLOCKED: {b}")

    result = run_controlled_tournament_v2(
        targets,
        scenarios=scenarios,
        platforms=("x", "reddit", "discord"),
        max_concurrent_models=3,
        max_retries=1,
        incremental_save_path=OUTPUT_PATH,
        resume_existing=True,
    )

    hist_after = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in HISTORICAL_FILES
        if p.exists()
    }
    assert hist_before == hist_after, "Historical tournament files changed!"

    total_items = sum(len(m["items"]) for m in result["models"])
    ok = sum(m["success_count"] for m in result["models"])
    rl = sum(m["rate_limited_count"] for m in result["models"])
    fail = sum(m["failure_count"] for m in result["models"])
    print(
        f"Completed run {result['benchmark_run_id']}: "
        f"planned={len(targets) * 12}, recorded={total_items}, success={ok}, "
        f"rate_limited={rl}, failed={fail}, cost_inr={result['total_cost_inr']}, "
        f"wall_ms={result['total_duration_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Comprehensive unit and integration tests for Phase 5 analysis engine."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from story.analysis import run_project_analysis
from story.candidates import discover_story_candidates
from story.classifier import ALGORITHM_VERSION, classify_event
from story.db import SCHEMA_VERSION, db_session, init_db
from story.episodes import reconstruct_episodes
from story.importer import import_pka_export
from story.repository import (
    get_analysis_summary,
    get_candidate_detail,
    get_project,
    get_project_timeline,
    list_story_candidates,
    set_project_storytelling_mode,
)
from tests.conftest import build_pka_export


def _make_row(
    event_id: str,
    *,
    conv_id: str = "conv-1",
    parent_id: str | None = None,
    is_subagent: bool = False,
    seq: int = 1,
    timestamp: str | None = "2026-10-26T10:00:00+00:00",
    original_type: str = "USER_INPUT",
    role: str = "user",
    content_type: str = "user_message",
    confidence: str | None = "high",
    content: object = "hello",
    tool_calls: list[dict] | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "project_id": "proj-1",
        "conversation_id": conv_id,
        "parent_conversation_id": parent_id,
        "is_subagent": 1 if is_subagent else 0,
        "sequence_number": seq,
        "timestamp": timestamp,
        "timestamp_source": "event" if timestamp else None,
        "original_type": original_type,
        "role": role,
        "content_type": content_type,
        "classification_confidence": confidence,
        "content_json": json.dumps(content),
        "tool_calls_json": json.dumps(tool_calls or []),
        "source_reference": f"sessions/{conv_id}.jsonl:L{seq}",
    }


def test_classification_of_all_original_event_types() -> None:
    req = classify_event(_make_row("e1", original_type="USER_INPUT", role="user", content_type="user_message", content="Build an API"))
    assert req.category == "USER_REQUIREMENT"
    assert req.evidence_type == "user_message"

    dec = classify_event(_make_row("e2", original_type="USER_INPUT", role="user", content_type="user_message", content="I approve Option A. Proceed with SQLite."))
    assert dec.category == "USER_DECISION"
    assert dec.evidence_type == "user_message"

    plan = classify_event(_make_row("e3", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_message", content="My plan: step 1 create db.py"))
    assert plan.category == "ASSISTANT_PLAN"
    assert plan.is_claim_only is True
    assert plan.evidence_type == "assistant_response"

    claim = classify_event(_make_row("e4", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_message", content="Implemented authentication and fixed all bugs."))
    assert claim.category == "ASSISTANT_CLAIM"
    assert claim.is_claim_only is True
    assert claim.evidence_type == "assistant_response"

    file_tc = classify_event(_make_row("e5", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "read_file", "args": {"Path": "a.py"}}]))
    assert file_tc.category == "FILE_OPERATION"
    assert file_tc.is_claim_only is False
    assert file_tc.evidence_type == "tool_call"

    test_tc = classify_event(_make_row("e6", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "run_command", "args": {"CommandLine": "pytest -v"}}]))
    assert test_tc.category == "TEST_EXECUTION"
    assert test_tc.evidence_type == "tool_call"

    ver_tc = classify_event(_make_row("e7", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "run_command", "args": {"CommandLine": "ruff check ."}}]))
    assert ver_tc.category == "VERIFICATION"

    sub_tc = classify_event(_make_row("e8", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "send_message", "args": {"Message": "done"}}]))
    assert sub_tc.category == "SUBAGENT_ACTIVITY"

    other_tc = classify_event(_make_row("e9", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "search_web", "args": {"query": "fastapi"}}]))
    assert other_tc.category == "TOOL_CALL"

    sys_ev = classify_event(_make_row("e10", original_type="SYSTEM_MESSAGE", role="system", content_type="system_message", content="System notice"))
    assert sys_ev.category == "SYSTEM_CONTEXT"

    chk_ev = classify_event(_make_row("e11", original_type="CHECKPOINT", role="system", content_type="context_checkpoint", content="checkpoint"))
    assert chk_ev.category == "SYSTEM_CONTEXT"

    err_ev = classify_event(_make_row("e12", original_type="ERROR_MESSAGE", role="system", content_type="error", content="Crash"))
    assert err_ev.category == "ERROR"

    tr_ev = classify_event(_make_row("e13", original_type="TOOL_RESULT", role="tool", content_type="tool_result", content="12 passed in 0.4s"))
    assert tr_ev.category == "TEST_RESULT"
    assert tr_ev.evidence_type == "tool_result"


def test_conservative_generic_handling_and_inferred_subtypes() -> None:
    cases = [
        ("Command exited with code 0\n=== 11 passed in 0.8s ===", "possible_test_output"),
        ("Traceback (most recent call last):\nSyntaxError: invalid syntax", "possible_error_output"),
        ("Command exited with code 0\nCommand output:\nok", "possible_command_output"),
        ("Made 1 replacement in D:\\Z_shared\\Story\\story\\db.py", "possible_file_modification_output"),
        ("Showing lines 1-50 of 100\nFile Path: `file:///a.py`", "possible_file_inspection_output"),
        ("Message sent to \"abc-123\".", "possible_background_task_result"),
        ("opaque blob without clear pattern", "unclassified_content"),
    ]
    for idx, (text, expected_subtype) in enumerate(cases):
        we = classify_event(
            _make_row(
                f"gen-{idx}",
                original_type="GENERIC",
                role="unknown",
                content_type="generic_event",
                confidence="ambiguous",
                content=text,
            )
        )
        # Never upgraded to verified TOOL_RESULT or TEST_RESULT
        assert we.category == "UNKNOWN"
        assert we.original_role == "unknown"
        assert we.original_content_type == "generic_event"
        assert we.original_confidence == "ambiguous"
        assert we.classification_confidence == "ambiguous"
        assert we.is_ambiguous is True
        assert we.evidence_type == "inference"
        assert we.inferred_subtype == expected_subtype
        assert we.classification_reason


def test_episode_grouping_time_gap_and_missing_timestamps() -> None:
    events = [
        classify_event(_make_row("e1", seq=1, timestamp="2026-10-26T10:00:00+00:00", content="Start")),
        classify_event(_make_row("e2", seq=2, timestamp="2026-10-26T10:05:00+00:00", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "read_file", "args": {}}])),
        # 2 hour gap -> should split
        classify_event(_make_row("e3", seq=3, timestamp="2026-10-26T12:10:00+00:00", original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "run_command", "args": {"CommandLine": "pytest"}}])),
        # missing timestamp in another conversation
        classify_event(_make_row("e4", conv_id="conv-no-ts", seq=1, timestamp=None, content="No timestamp request")),
    ]
    episodes = reconstruct_episodes(events, gap_threshold_seconds=1800)
    assert len(episodes) == 3

    ep1, ep2, ep3 = episodes[0], episodes[1], episodes[2]
    assert ep1.conversation_id == "conv-1"
    assert ep1.first_sequence_number == 1
    assert ep1.last_sequence_number == 2
    assert ep1.segmentation_reason == "conversation_start"

    assert ep2.conversation_id == "conv-1"
    assert ep2.first_sequence_number == 3
    assert "time_gap_exceeded" in ep2.segmentation_reason
    assert ep2.episode_type == "Testing"

    assert ep3.conversation_id == "conv-no-ts"
    assert ep3.timestamp_known is False
    assert ep3.start_timestamp is None


def test_timestamp_collisions_parent_subagent_and_candidates(tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path / "export")
    db_path = tmp_path / "story.db"
    imp = import_pka_export(db_path, export_dir)
    assert imp.status == "SUCCESS"

    res = run_project_analysis(db_path, "demo-proj")
    assert res.status == "SUCCESS"
    assert res.event_count == 3
    assert res.work_event_count == 3
    assert res.episode_count == 2  # parent-1 and sub-1 are separate conversations
    assert res.candidate_count >= 1

    timeline = get_project_timeline(db_path, "demo-proj")
    assert timeline["total"] == 2
    assert any(ep["is_subagent"] for ep in timeline["episodes"])
    assert any(not ep["is_subagent"] for ep in timeline["episodes"])

    # Now force an exact timestamp collision between parent-1 and sub-1 and re-analyze
    with db_session(db_path) as conn:
        with conn:
            conn.execute(
                "UPDATE conversation_events SET timestamp = '2026-11-01T10:00:00Z' WHERE conversation_id = 'sub-1'"
            )
    res2 = run_project_analysis(db_path, "demo-proj", force=True)
    assert res2.status == "SUCCESS"
    timeline2 = get_project_timeline(db_path, "demo-proj")
    assert all(ep["has_concurrent_siblings"] is True for ep in timeline2["episodes"])

    cands = list_story_candidates(db_path, "demo-proj")
    assert cands["total"] >= 1
    detail = get_candidate_detail(db_path, cands["candidates"][0]["candidate_id"])
    assert detail is not None
    assert len(detail["evidence_references"]) >= 1
    assert all(ev["source_event_id"] and ev["source_reference"] for ev in detail["evidence_references"])
    assert all(ev["is_verified"] is False for ev in detail["evidence_references"])


def test_analysis_idempotency_and_reanalysis_on_change(tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path / "export")
    db_path = tmp_path / "story.db"
    import_pka_export(db_path, export_dir)

    r1 = run_project_analysis(db_path, "demo-proj")
    assert r1.status == "SUCCESS"

    r2 = run_project_analysis(db_path, "demo-proj")
    assert r2.status == "SKIPPED_UNCHANGED"

    # Verify no duplicate work_events or episodes
    summary = get_analysis_summary(db_path, "demo-proj")
    assert summary["total_work_events"] == 3
    assert summary["total_episodes"] == 2

    # Force re-run with different gap threshold -> creates new run, replaces cleanly without duplicates
    r3 = run_project_analysis(db_path, "demo-proj", gap_threshold_seconds=60)
    assert r3.status == "SUCCESS"
    assert r3.run_id != r1.run_id
    summary2 = get_analysis_summary(db_path, "demo-proj")
    assert summary2["total_work_events"] == 3


def test_failed_analysis_rollback_preserves_previous_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_dir = build_pka_export(tmp_path / "export")
    db_path = tmp_path / "story.db"
    import_pka_export(db_path, export_dir)

    r1 = run_project_analysis(db_path, "demo-proj")
    assert r1.status == "SUCCESS"

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated candidate discovery crash")

    monkeypatch.setattr("story.analysis.discover_story_candidates", _boom)

    r2 = run_project_analysis(db_path, "demo-proj", force=True)
    assert r2.status == "FAILED"
    assert "Simulated candidate discovery crash" in r2.message

    # Previous successful work_events, episodes, and candidates must still be intact!
    summary = get_analysis_summary(db_path, "demo-proj")
    assert summary["total_work_events"] == 3
    assert summary["total_episodes"] == 2
    assert summary["total_candidates"] >= 1
    assert summary["latest_run"]["status"] == "FAILED"
    assert summary["latest_success_run"]["run_id"] == r1.run_id


def test_additive_v1_to_v2_migration_preserves_existing_data(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            project_name TEXT NOT NULL,
            latest_manifest_hash TEXT,
            latest_import_status TEXT NOT NULL,
            latest_imported_at TEXT,
            latest_exported_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            extra_fields_json TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO projects (project_id, project_name, latest_import_status, created_at, updated_at)
        VALUES ('legacy-proj', 'Legacy Project', 'SUCCESS', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path)

    with db_session(db_path) as c2:
        ver = c2.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()["v"]
        assert ver == SCHEMA_VERSION
        tables = {r["name"] for r in c2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"analysis_runs", "work_events", "development_episodes", "story_candidates", "story_candidate_evidence"}.issubset(tables)

    proj = get_project(db_path, "legacy-proj")
    assert proj is not None
    assert proj["project_name"] == "Legacy Project"
    assert proj["storytelling_mode"] == "retrospective"

    updated = set_project_storytelling_mode(db_path, "legacy-proj", "live")
    assert updated is not None
    assert updated["storytelling_mode"] == "live"


def test_mixed_timezone_timestamps_and_string_tool_args(tmp_path: Path) -> None:
    # String-encoded tool_calls args should not raise AttributeError
    tc_json_str = classify_event(
        _make_row(
            "tc-str",
            original_type="PLANNER_RESPONSE",
            role="assistant",
            content_type="assistant_tool_call",
            content=None,
            tool_calls=[{"name": "run_command", "args": '{"CommandLine": "pytest -q"}'}],
        )
    )
    assert tc_json_str.category == "TEST_EXECUTION"

    tc_plain_str = classify_event(
        _make_row(
            "tc-plain",
            original_type="PLANNER_RESPONSE",
            role="assistant",
            content_type="assistant_tool_call",
            content=None,
            tool_calls=[{"name": "run_command", "args": "pytest -k smoke"}],
        )
    )
    assert tc_plain_str.category == "TEST_EXECUTION"

    # Mixed naive & offset-aware timestamps should not raise TypeError
    e1 = classify_event(_make_row("m1", seq=1, timestamp="2026-10-26T10:00:00"))
    e2 = classify_event(_make_row("m2", seq=2, timestamp="2026-10-26T15:35:00+05:30"))  # 10:05 UTC
    e3 = classify_event(_make_row("m3", seq=3, timestamp="2026-10-26T09:50:00+00:00"))  # earliest UTC
    eps = reconstruct_episodes([e1, e2, e3], gap_threshold_seconds=1800)
    assert len(eps) == 1
    assert eps[0].start_timestamp == "2026-10-26T09:50:00+00:00"
    assert eps[0].end_timestamp == "2026-10-26T15:35:00+05:30"

    # In-place timestamp update should invalidate fingerprint without force=True
    export_dir = build_pka_export(tmp_path / "export")
    db_path = tmp_path / "story.db"
    import_pka_export(db_path, export_dir)
    r1 = run_project_analysis(db_path, "demo-proj")
    assert r1.status == "SUCCESS"
    with db_session(db_path) as conn:
        with conn:
            conn.execute(
                "UPDATE conversation_events SET timestamp = '2026-11-01T10:00:00Z' WHERE conversation_id = 'sub-1'"
            )
    r2 = run_project_analysis(db_path, "demo-proj")
    assert r2.status == "SUCCESS"
    assert r2.run_id != r1.run_id


def test_user_decision_vs_user_requirement_on_long_specs_and_explicit_decisions() -> None:
    long_spec_approved = (
        "<USER_REQUEST>\n# Phase 2: Complete Technical Audit\n\n## Objective\n"
        "Implement the approved schema and proceed with the migration.\n"
        "## Requirements\n- Preserve existing data.\n</USER_REQUEST>"
        "<ADDITIONAL_METADATA>2026-12-05</ADDITIONAL_METADATA>"
    )
    assert classify_event(_make_row("u1", original_type="USER_INPUT", role="user", content=long_spec_approved)).category == "USER_REQUIREMENT"

    long_spec_proceed = (
        "<USER_REQUEST>\n# Phase 3: Exporter\n\n## Requirements\n"
        "Please proceed with building the JSONL exporter and confirm that tests pass.\n</USER_REQUEST>"
    )
    assert classify_event(_make_row("u2", original_type="USER_INPUT", role="user", content=long_spec_proceed)).category == "USER_REQUIREMENT"

    explicit_approval = "<USER_REQUEST>\nI approve Option B (SQLite WAL mode) for local storage.\n</USER_REQUEST>"
    assert classify_event(_make_row("u3", original_type="USER_INPUT", role="user", content=explicit_approval)).category == "USER_DECISION"

    explicit_rejection = "<USER_REQUEST>\nI reject the cloud database proposal; keep it local-only.\n</USER_REQUEST>"
    assert classify_event(_make_row("u4", original_type="USER_INPUT", role="user", content=explicit_rejection)).category == "USER_DECISION"

    feature_req = "<USER_REQUEST>\nAdd pagination support to the conversation timeline.\n</USER_REQUEST>"
    assert classify_event(_make_row("u5", original_type="USER_INPUT", role="user", content=feature_req)).category == "USER_REQUIREMENT"

    constraint_req = "<USER_REQUEST>\nUse Python 3.11+ and SQLite without introducing an ORM.\n</USER_REQUEST>"
    assert classify_event(_make_row("u6", original_type="USER_INPUT", role="user", content=constraint_req)).category == "USER_REQUIREMENT"

    confirm_question = "<USER_REQUEST>\nShould we proceed with Option A or Option B?\n</USER_REQUEST>"
    assert classify_event(_make_row("u7", original_type="USER_INPUT", role="user", content=confirm_question)).category == "USER_REQUIREMENT"


def test_tool_call_summary_enrichment_and_secret_redaction() -> None:
    ev = classify_event(
        _make_row(
            "tc-rich",
            original_type="PLANNER_RESPONSE",
            role="assistant",
            content_type="assistant_tool_call",
            content=None,
            tool_calls=[
                {"name": "edit_file", "args": {"Path": "D:\\Z_shared\\Story\\story\\classifier.py"}},
                {"name": "run_command", "args": {"CommandLine": "python -m pytest -v"}},
            ],
        )
    )
    assert ev.evidence_type == "tool_call"
    assert "edit_file:" in ev.text_preview
    assert "story/classifier.py" in ev.text_preview
    assert "run_command: python -m pytest -v" in ev.text_preview

    ev_secret = classify_event(
        _make_row(
            "tc-sec",
            original_type="PLANNER_RESPONSE",
            role="assistant",
            content_type="assistant_tool_call",
            content=None,
            tool_calls=[
                {"name": "http_call", "args": {"api_key": "sk-supersecret1234567890", "CommandLine": "curl -H 'Authorization: Bearer secret_tok_123' https://example.com"}},
            ],
        )
    )
    assert "supersecret" not in ev_secret.text_preview
    assert "secret_tok_123" not in ev_secret.text_preview
    assert "[REDACTED]" in ev_secret.text_preview


def test_candidate_filtering_and_genuine_multi_story_preservation() -> None:
    # 1. Single VERIFICATION call alone should NOT emit TESTING_AND_VERIFICATION
    e_req = classify_event(_make_row("r1", seq=1, original_type="USER_INPUT", role="user", content="Check lint"))
    e_ver = classify_event(
        _make_row(
            "r2",
            seq=2,
            original_type="PLANNER_RESPONSE",
            role="assistant",
            content_type="assistant_tool_call",
            content=None,
            tool_calls=[{"name": "run_command", "args": {"CommandLine": "ruff check ."}}],
        )
    )
    # 2. System subagent notification alone should NOT emit INTEGRATION
    e_sys1 = classify_event(
        _make_row("r3", seq=3, original_type="SYSTEM_MESSAGE", role="system", content="sender=sub-1 subagent finished")
    )
    e_sys2 = classify_event(
        _make_row("r4", seq=4, original_type="SYSTEM_MESSAGE", role="system", content="sender=sub-2 subagent finished")
    )
    eps = reconstruct_episodes([e_req, e_ver, e_sys1, e_sys2])
    cands = discover_story_candidates("p1", eps, [e_req, e_ver, e_sys1, e_sys2])
    types = {c.candidate_type for c in cands}
    assert "TESTING_AND_VERIFICATION" not in types
    assert "INTEGRATION" not in types

    # 3. Genuine multiple distinct stories in one Implementation episode (FEATURE_IMPLEMENTATION + INTEGRATION)
    impl_events = [
        classify_event(_make_row(f"f{i}", seq=i, original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "edit_file", "args": {"Path": f"src/m{i}.py"}}]))
        for i in range(1, 11)
    ]
    sub_ev = classify_event(_make_row("f11", seq=11, original_type="PLANNER_RESPONSE", role="assistant", content_type="assistant_tool_call", content=None, tool_calls=[{"name": "send_message", "args": {"Recipient": "worker-1", "Message": "Run audit"}}]))
    all_ev = impl_events + [sub_ev]
    ep_multi = reconstruct_episodes(all_ev)
    assert len(ep_multi) == 1
    assert ep_multi[0].episode_type == "Implementation"
    cands_multi = discover_story_candidates("p1", ep_multi, all_ev)
    multi_types = {c.candidate_type for c in cands_multi}
    assert "FEATURE_IMPLEMENTATION" in multi_types
    assert "INTEGRATION" in multi_types

"""Tests for PKA export validation, transactional import, and data preservation."""

from __future__ import annotations

import json
from pathlib import Path

from story.analysis import run_project_analysis
from story.db import db_session
from story.importer import import_pka_export
from story.repository import get_conversation, get_conversation_events, list_projects
from tests.conftest import build_pka_export


def test_valid_import_preserves_structure_unknown_fields_and_relationships(tmp_path: Path, tmp_db: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    res = import_pka_export(tmp_db, export_dir)

    assert res.status == "SUCCESS"
    assert res.project_id == "demo-proj"
    assert res.conversation_count == 2
    assert res.parent_count == 1
    assert res.subagent_count == 1
    assert res.event_count == 3
    assert res.artifact_count == 2

    projects = list_projects(tmp_db)
    assert len(projects) == 1
    assert projects[0]["project_name"] == "Demo Project"

    parent_conv = get_conversation(tmp_db, "parent-1")
    assert parent_conv is not None
    assert parent_conv["is_subagent"] is False
    assert len(parent_conv["children"]) == 1
    assert parent_conv["children"][0]["conversation_id"] == "sub-1"
    assert len(parent_conv["artifacts"]) == 1

    parent_events = get_conversation_events(tmp_db, "parent-1")["events"]
    assert len(parent_events) == 2
    # Unknown field preserved
    assert parent_events[0]["extra_fields"]["custom_unknown_field"] == {"nested": [1, 2, 3]}
    # Structured dict content NOT converted to string
    assert isinstance(parent_events[1]["content"], dict)
    assert parent_events[1]["content"] == {"structured": True, "steps": ["a", "b"]}
    assert parent_events[1]["tool_calls"][0]["name"] == "read_file"

    sub_events = get_conversation_events(tmp_db, "sub-1")["events"]
    assert len(sub_events) == 1
    assert sub_events[0]["original_type"] == "CUSTOM_UNKNOWN_EVENT"
    assert sub_events[0]["role"] == "unknown"
    assert sub_events[0]["is_ambiguous"] is True
    assert sub_events[0]["warnings"] == ["AMBIGUOUS_GENERIC_EVENT"]


def test_duplicate_import_is_skipped_without_duplicating_events(tmp_path: Path, tmp_db: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    first = import_pka_export(tmp_db, export_dir)
    assert first.status == "SUCCESS"

    second = import_pka_export(tmp_db, export_dir)
    assert second.status == "SKIPPED_UNCHANGED"

    with db_session(tmp_db) as conn:
        cnt = conn.execute("SELECT COUNT(*) AS c FROM conversation_events").fetchone()["c"]
        assert cnt == 3


def test_metadata_only_refresh_preserves_imported_events(tmp_path: Path, tmp_db: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    assert import_pka_export(tmp_db, export_dir).status == "SUCCESS"
    analysis = run_project_analysis(tmp_db, "demo-proj")
    original_events = get_conversation_events(tmp_db, "parent-1")
    manifest_path = export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sessions"]["parent-1"]["title"] = "Corrected title"
    manifest["sessions"]["parent-1"]["artifacts"][0]["rel_path"] = "raw/artifacts/revised-plan.md"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = import_pka_export(tmp_db, export_dir)
    assert result.status == "SUCCESS"
    assert get_conversation(tmp_db, "parent-1")["title"] == "Corrected title"
    assert get_conversation(tmp_db, "parent-1")["artifacts"][0]["rel_path"] == "raw/artifacts/revised-plan.md"
    assert get_conversation_events(tmp_db, "parent-1") == original_events
    refreshed = run_project_analysis(tmp_db, "demo-proj")
    assert refreshed.status == "SUCCESS"
    assert refreshed.input_fingerprint != analysis.input_fingerprint
    assert import_pka_export(tmp_db, export_dir).status == "SKIPPED_UNCHANGED"


def test_scoped_selection_and_delta_preserve_history(tmp_path: Path, tmp_db: Path) -> None:
    root = build_pka_export(tmp_path)
    original = import_pka_export(tmp_db, root)
    assert original.status == "SUCCESS"
    manifest_path = root / "manifest.json"
    complete_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = {
        **complete_manifest,
        "sessions": {"sub-1": complete_manifest["sessions"]["sub-1"]},
        "summary": {"exported_sessions": 1, "total_events_exported": 1},
        "import_scope": "scoped",
    }
    manifest_path.write_text(json.dumps(selection), encoding="utf-8")
    scoped = import_pka_export(tmp_db, root)
    assert scoped.status == "SUCCESS"
    assert get_conversation(tmp_db, "parent-1") is not None

    replacement = build_pka_export(
        tmp_path / "correction",
        sessions_spec=[{
            "session_id": "parent-1",
            "title": "Corrected",
            "events": [{
                "project_id": "demo-proj", "conversation_id": "parent-1", "event_id": "parent-1:L1",
                "sequence_number": 1, "original_type": "USER_INPUT", "role": "user",
                "content_type": "user_message", "content": "Corrected event",
                "source_reference": "sessions/parent-1/raw/transcript_full.jsonl#L1",
            }],
        }],
        extra_manifest_fields={"import_scope": "delta", "base_manifest_sha256": original.manifest_sha256},
    )
    assert import_pka_export(tmp_db, replacement).status == "FAILED"
    assert get_conversation(tmp_db, "parent-1")["title"] == "Parent Session"
    delta_path = replacement / "manifest.json"
    delta = json.loads(delta_path.read_text(encoding="utf-8"))
    delta["base_manifest_sha256"] = scoped.manifest_sha256
    delta_path.write_text(json.dumps(delta), encoding="utf-8")

    def interrupt(_conn: object) -> None:
        raise RuntimeError("Interrupted after archiving the previous source")

    assert import_pka_export(tmp_db, replacement, _before_commit_hook=interrupt).status == "FAILED"
    assert get_conversation(tmp_db, "parent-1")["title"] == "Parent Session"
    with db_session(tmp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM archived_conversations").fetchone()[0] == 0

    assert import_pka_export(tmp_db, replacement).status == "SUCCESS"
    assert import_pka_export(tmp_db, replacement).status == "SKIPPED_UNCHANGED"
    assert get_conversation(tmp_db, "sub-1") is not None
    assert get_conversation_events(tmp_db, "parent-1")["events"][0]["content"] == "Corrected event"

    del delta["import_scope"]
    del delta["base_manifest_sha256"]
    delta_path.write_text(json.dumps(delta), encoding="utf-8")
    assert import_pka_export(tmp_db, replacement).status == "SUCCESS"
    assert get_conversation(tmp_db, "sub-1") is None
    with db_session(tmp_db) as conn:
        archives = {
            row["conversation_id"]: json.loads(row["snapshot_json"])
            for row in conn.execute("SELECT conversation_id, snapshot_json FROM archived_conversations")
        }
    assert len(archives["parent-1"]["events"]) == 2
    assert archives["parent-1"]["artifacts"][0]["rel_path"] == "raw/artifacts/plan.md"
    assert archives["sub-1"]["events"][0]["event_id"] == "sub-1:L1"


def test_changed_export_replaces_affected_conversation_atomically(tmp_path: Path, tmp_db: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    assert import_pka_export(tmp_db, export_dir).status == "SUCCESS"

    # Rebuild with updated sub-1 event
    updated_dir = build_pka_export(
        tmp_path / "v2",
        sessions_spec=[
            {
                "session_id": "parent-1",
                "parent_conversation_id": None,
                "is_subagent": False,
                "title": "Parent Session",
                "artifacts": [{"rel_path": "raw/artifacts/plan.md", "sha256": "a" * 64, "size_bytes": 120}],
                "events": [
                    {
                        "project_id": "demo-proj",
                        "conversation_id": "parent-1",
                        "parent_conversation_id": None,
                        "is_subagent": False,
                        "event_id": "parent-1:L1",
                        "sequence_number": 1,
                        "original_type": "USER_INPUT",
                        "role": "user",
                        "content_type": "user_message",
                        "content": "Updated prompt",
                        "source_reference": "sessions/parent-1/raw/transcript_full.jsonl#L1",
                    }
                ],
            }
        ],
    )
    res = import_pka_export(tmp_db, updated_dir)
    assert res.status == "SUCCESS"
    assert res.replaced_conversations == 1
    assert res.conversation_count == 1
    assert res.event_count == 1

    # Old sub-1 should be removed
    assert get_conversation(tmp_db, "sub-1") is None
    events = get_conversation_events(tmp_db, "parent-1")["events"]
    assert len(events) == 1
    assert events[0]["content"] == "Updated prompt"


def test_interrupted_import_rolls_back_without_destroying_previous_data(tmp_path: Path, tmp_db: Path) -> None:
    export_v1 = build_pka_export(tmp_path / "v1")
    assert import_pka_export(tmp_db, export_v1).status == "SUCCESS"

    export_v2 = build_pka_export(
        tmp_path / "v2",
        extra_manifest_fields={"exported_at": "2026-11-02T10:00:00+00:00"},
    )

    def boom(_conn: object) -> None:
        raise RuntimeError("Simulated crash before commit")

    res = import_pka_export(tmp_db, export_v2, _before_commit_hook=boom)
    assert res.status == "FAILED"
    assert any(i.code == "IMPORT_TRANSACTION_FAILED" for i in res.issues)

    # Original data must still be intact
    projects = list_projects(tmp_db)
    assert len(projects) == 1
    assert projects[0]["event_count"] == 3


def test_rejects_incomplete_export_sha256_mismatch_and_corrupted_jsonl(tmp_path: Path, tmp_db: Path) -> None:
    # 1. Partial/incomplete export status
    partial_dir = build_pka_export(tmp_path / "partial", export_status="INCOMPLETE")
    res_partial = import_pka_export(tmp_db, partial_dir)
    assert res_partial.status == "FAILED"
    assert any(i.code == "INCOMPLETE_EXPORT_STATUS" for i in res_partial.issues)

    # 2. SHA-256 mismatch
    sha_dir = build_pka_export(tmp_path / "bad_sha")
    manifest_path = sha_dir / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["sessions"]["sub-1"]["export_file_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    res_sha = import_pka_export(tmp_db, sha_dir)
    assert res_sha.status == "FAILED"
    assert any(i.code == "EXPORT_FILE_SHA256_MISMATCH" for i in res_sha.issues)

    # 3. Corrupted JSONL
    corrupt_dir = build_pka_export(tmp_path / "corrupt")
    (corrupt_dir / "sessions" / "sub-1.jsonl").write_text("{not valid json\n", encoding="utf-8")
    res_corrupt = import_pka_export(tmp_db, corrupt_dir)
    assert res_corrupt.status == "FAILED"
    assert any(i.code == "INVALID_JSONL_SYNTAX" for i in res_corrupt.issues)

    # None of these failed imports should have created a project row
    assert list_projects(tmp_db) == []


def test_rejects_bad_manifest_version_and_missing_parent(tmp_path: Path, tmp_db: Path) -> None:
    bad_ver = build_pka_export(tmp_path / "bad_ver", manifest_version="9.0.0")
    res_ver = import_pka_export(tmp_db, bad_ver)
    assert res_ver.status == "FAILED"
    assert any(i.code == "UNSUPPORTED_MANIFEST_VERSION" for i in res_ver.issues)

    orphan_sub = build_pka_export(
        tmp_path / "orphan",
        sessions_spec=[
            {
                "session_id": "sub-only",
                "parent_conversation_id": "missing-parent",
                "is_subagent": True,
                "events": [
                    {
                        "project_id": "demo-proj",
                        "conversation_id": "sub-only",
                        "parent_conversation_id": "missing-parent",
                        "is_subagent": True,
                        "event_id": "sub-only:L1",
                        "sequence_number": 1,
                        "original_type": "SYSTEM_MESSAGE",
                        "role": "system",
                        "content_type": "system_message",
                        "content": "hi",
                        "source_reference": "sessions/sub-only/raw/transcript_full.jsonl#L1",
                    }
                ],
            }
        ],
    )
    res_orphan = import_pka_export(tmp_db, orphan_sub)
    assert res_orphan.status == "FAILED"
    assert any(i.code == "UNKNOWN_PARENT_CONVERSATION_ID" for i in res_orphan.issues)

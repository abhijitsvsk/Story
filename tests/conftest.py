"""Pytest fixtures for isolated temporary databases and synthetic PKA exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from story.api import create_app


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_pka_export(
    root: Path,
    *,
    project_id: str = "demo-proj",
    project_name: str = "Demo Project",
    export_status: str = "COMPLETE",
    manifest_version: str = "1.0.0",
    sessions_spec: list[dict[str, Any]] | None = None,
    extra_manifest_fields: dict[str, Any] | None = None,
) -> Path:
    """Create a valid (or intentionally customized) PKA export directory in tmp_path."""
    export_dir = root / project_id
    sessions_dir = export_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    if sessions_spec is None:
        sessions_spec = [
            {
                "session_id": "parent-1",
                "parent_conversation_id": None,
                "is_subagent": False,
                "title": "Parent Session",
                "artifacts": [
                    {"rel_path": "raw/artifacts/plan.md", "sha256": "a" * 64, "size_bytes": 120},
                ],
                "events": [
                    {
                        "schema_version": "1.0.0",
                        "project_id": project_id,
                        "conversation_id": "parent-1",
                        "parent_conversation_id": None,
                        "is_subagent": False,
                        "event_id": "parent-1:L1",
                        "sequence_number": 1,
                        "source_line_number": 1,
                        "step_index": 0,
                        "timestamp": "2026-11-01T10:00:00Z",
                        "timestamp_source": "event.created_at",
                        "source": "USER",
                        "original_type": "USER_INPUT",
                        "role": "user",
                        "content_type": "user_message",
                        "classification_confidence": "high",
                        "content": "Build the feature <script>alert('xss')</script>",
                        "tool_calls": [],
                        "tool_name": None,
                        "has_thinking": False,
                        "extra_metadata": {"status": "DONE"},
                        "source_reference": "sessions/parent-1/raw/transcript_full.jsonl#L1",
                        "source_line_sha256": "b" * 64,
                        "content_hash": "c" * 64,
                        "attachment_references": [],
                        "warnings": [],
                        "custom_unknown_field": {"nested": [1, 2, 3]},
                    },
                    {
                        "schema_version": "1.0.0",
                        "project_id": project_id,
                        "conversation_id": "parent-1",
                        "parent_conversation_id": None,
                        "is_subagent": False,
                        "event_id": "parent-1:L2",
                        "sequence_number": 2,
                        "source_line_number": 2,
                        "step_index": 1,
                        "timestamp": "2026-11-01T10:00:05Z",
                        "timestamp_source": "event.created_at",
                        "source": "MODEL",
                        "original_type": "PLANNER_RESPONSE",
                        "role": "assistant",
                        "content_type": "assistant_message_and_tool_call",
                        "classification_confidence": "high",
                        "content": {"structured": True, "steps": ["a", "b"]},
                        "tool_calls": [{"tool_call_index": 0, "name": "read_file", "args": {"path": "x.py"}}],
                        "tool_name": "read_file",
                        "has_thinking": True,
                        "extra_metadata": {"status": "DONE"},
                        "source_reference": "sessions/parent-1/raw/transcript_full.jsonl#L2",
                        "source_line_sha256": "d" * 64,
                        "content_hash": "e" * 64,
                        "attachment_references": ["raw/artifacts/plan.md"],
                        "warnings": [],
                    },
                ],
            },
            {
                "session_id": "sub-1",
                "parent_conversation_id": "parent-1",
                "is_subagent": True,
                "title": "",
                "artifacts": [
                    {"rel_path": "raw/artifacts/sub.md", "sha256": "f" * 64, "size_bytes": 55},
                ],
                "events": [
                    {
                        "schema_version": "1.0.0",
                        "project_id": project_id,
                        "conversation_id": "sub-1",
                        "parent_conversation_id": "parent-1",
                        "is_subagent": True,
                        "event_id": "sub-1:L1",
                        "sequence_number": 1,
                        "source_line_number": 1,
                        "step_index": 0,
                        "timestamp": "2026-11-01T10:01:00Z",
                        "timestamp_source": "event.created_at",
                        "source": "MODEL",
                        "original_type": "CUSTOM_UNKNOWN_EVENT",
                        "role": "unknown",
                        "content_type": "generic_event",
                        "classification_confidence": "ambiguous",
                        "content": "Unclassified payload",
                        "tool_calls": [],
                        "tool_name": None,
                        "has_thinking": False,
                        "extra_metadata": {},
                        "source_reference": "sessions/sub-1/raw/transcript_full.jsonl#L1",
                        "source_line_sha256": "1" * 64,
                        "content_hash": "2" * 64,
                        "attachment_references": [],
                        "warnings": ["AMBIGUOUS_GENERIC_EVENT"],
                    }
                ],
            },
        ]

    sessions_manifest: dict[str, Any] = {}
    total_events = 0

    for spec in sessions_spec:
        sid = spec["session_id"]
        rel_export = f"sessions/{sid}.jsonl"
        jsonl_path = export_dir / rel_export
        lines = [json.dumps(ev, ensure_ascii=False) for ev in spec["events"]]
        payload = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
        jsonl_path.write_bytes(payload)

        sessions_manifest[sid] = {
            "session_id": sid,
            "parent_conversation_id": spec.get("parent_conversation_id"),
            "is_subagent": spec.get("is_subagent", False),
            "title": spec.get("title", ""),
            "last_modified_time": spec.get("last_modified_time", "2026-11-01 10:01:00+00:00"),
            "status": spec.get("status", "EXPORTED"),
            "error": None,
            "source_transcript": "raw/transcript_full.jsonl",
            "is_truncated_source": False,
            "source_transcript_sha256": "0" * 64,
            "source_metadata_sha256": "0" * 64,
            "source_checksums_sha256": "0" * 64,
            "export_file": rel_export,
            "export_file_sha256": _sha256_bytes(payload),
            "export_file_size_bytes": len(payload),
            "event_count": len(spec["events"]),
            "corrupted_line_count": spec.get("corrupted_line_count", 0),
            "artifacts": spec.get("artifacts", []),
            "schema_version": "1.0.0",
            "exporter_version": "0.1.0",
        }
        total_events += len(spec["events"])

    manifest: dict[str, Any] = {
        "manifest_version": manifest_version,
        "schema_version": "1.0.0",
        "exporter_version": "0.1.0",
        "project_id": project_id,
        "project_name": project_name,
        "exported_at": "2026-11-01T10:05:00+00:00",
        "export_status": export_status,
        "incremental_mode": False,
        "thinking_excluded": True,
        "summary": {
            "total_archived_sessions": len(sessions_manifest),
            "exported_sessions": len(sessions_manifest),
            "skipped_unchanged_sessions": 0,
            "incomplete_sessions": 0,
            "failed_sessions": 0,
            "stale_export_files_detected": 0,
            "total_events_exported": total_events,
        },
        "sessions": sessions_manifest,
        "stale_exports": [],
    }
    if extra_manifest_fields:
        manifest.update(extra_manifest_fields)

    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return export_dir


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "test_story.db"


@pytest.fixture
def client(tmp_db: Path) -> TestClient:
    app = create_app(db_path=tmp_db)
    return TestClient(app)

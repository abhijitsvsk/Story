"""PKA content export validator and transactional SQLite importer."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from story.db import get_connection, init_db
from story.models import ImportResult, ValidationIssue

SUPPORTED_MANIFEST_MAJOR = "1"

KNOWN_MANIFEST_KEYS = {
    "manifest_version",
    "schema_version",
    "exporter_version",
    "project_id",
    "project_name",
    "exported_at",
    "export_status",
    "incremental_mode",
    "import_scope",
    "base_manifest_sha256",
    "thinking_excluded",
    "summary",
    "sessions",
    "stale_exports",
}

KNOWN_SESSION_KEYS = {
    "session_id",
    "parent_conversation_id",
    "is_subagent",
    "title",
    "last_modified_time",
    "status",
    "error",
    "source_transcript",
    "is_truncated_source",
    "source_transcript_sha256",
    "source_metadata_sha256",
    "source_checksums_sha256",
    "export_file",
    "export_file_sha256",
    "export_file_size_bytes",
    "event_count",
    "corrupted_line_count",
    "artifacts",
    "schema_version",
    "exporter_version",
}

KNOWN_EVENT_KEYS = {
    "schema_version",
    "project_id",
    "conversation_id",
    "parent_conversation_id",
    "is_subagent",
    "event_id",
    "sequence_number",
    "source_line_number",
    "step_index",
    "timestamp",
    "timestamp_source",
    "source",
    "original_type",
    "role",
    "content_type",
    "classification_confidence",
    "content",
    "tool_calls",
    "tool_name",
    "has_thinking",
    "extra_metadata",
    "source_reference",
    "source_line_sha256",
    "content_hash",
    "attachment_references",
    "warnings",
}

KNOWN_ARTIFACT_KEYS = {"rel_path", "sha256", "size_bytes"}


@dataclass
class ValidatedExport:
    """Validated in-memory representation of a PKA export ready for DB import."""

    export_dir: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    project_id: str
    project_name: str
    import_scope: str
    sessions: dict[str, dict[str, Any]]
    events_by_session: dict[str, list[dict[str, Any]]]
    total_events: int
    total_artifacts: int
    parent_count: int
    subagent_count: int


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extra_fields(obj: dict[str, Any], known_keys: set[str]) -> str:
    extra = {k: v for k, v in obj.items() if k not in known_keys}
    return json.dumps(extra, ensure_ascii=False)


def _resolve_safe_path(base_dir: Path, rel_path: str) -> Path | None:
    if not rel_path or Path(rel_path).is_absolute():
        return None
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / rel_path).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError:
        return None
    return candidate


def validate_pka_export(export_dir: Path) -> tuple[ValidatedExport | None, list[ValidationIssue]]:
    """Validate a PKA export directory without mutating anything."""
    issues: list[ValidationIssue] = []
    export_dir = Path(export_dir)

    if not export_dir.exists() or not export_dir.is_dir():
        issues.append(
            ValidationIssue(
                code="EXPORT_DIR_NOT_FOUND",
                message=f"Export directory does not exist: {export_dir}",
                location=str(export_dir),
            )
        )
        return None, issues

    manifest_path = export_dir / "manifest.json"
    if not manifest_path.is_file():
        issues.append(
            ValidationIssue(
                code="MANIFEST_NOT_FOUND",
                message="manifest.json was not found in the export directory.",
                location=str(manifest_path),
            )
        )
        return None, issues

    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, ValueError) as exc:
        issues.append(
            ValidationIssue(
                code="MANIFEST_INVALID_JSON",
                message=f"Failed to parse manifest.json: {exc}",
                location=str(manifest_path),
            )
        )
        return None, issues

    if not isinstance(manifest, dict):
        issues.append(
            ValidationIssue(
                code="MANIFEST_NOT_OBJECT",
                message="manifest.json must be a JSON object.",
                location=str(manifest_path),
            )
        )
        return None, issues

    manifest_version = manifest.get("manifest_version")
    if not isinstance(manifest_version, str) or not manifest_version.strip():
        issues.append(
            ValidationIssue(
                code="MISSING_MANIFEST_VERSION",
                message="manifest_version is missing or empty.",
                location="manifest.json",
            )
        )
    elif manifest_version.split(".", 1)[0] != SUPPORTED_MANIFEST_MAJOR:
        issues.append(
            ValidationIssue(
                code="UNSUPPORTED_MANIFEST_VERSION",
                message=f"Unsupported manifest_version '{manifest_version}'. Expected major version {SUPPORTED_MANIFEST_MAJOR}.",
                location="manifest.json",
            )
        )

    project_id = manifest.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        issues.append(
            ValidationIssue(
                code="MISSING_PROJECT_ID",
                message="project_id is missing or empty.",
                location="manifest.json",
            )
        )
        project_id = ""

    project_name = manifest.get("project_name")
    if not isinstance(project_name, str) or not project_name.strip():
        project_name = project_id

    export_status = manifest.get("export_status")
    if export_status != "COMPLETE":
        issues.append(
            ValidationIssue(
                code="INCOMPLETE_EXPORT_STATUS",
                message=f"Export status must be 'COMPLETE', got {export_status!r}.",
                location="manifest.json",
            )
        )

    import_scope = manifest.get("import_scope", "full")
    if import_scope not in ("full", "scoped", "delta"):
        issues.append(ValidationIssue(
            "INVALID_IMPORT_SCOPE", "Import scope must be full, scoped or delta.", "manifest.json"
        ))
    if import_scope == "delta":
        base = manifest.get("base_manifest_sha256")
        if not isinstance(base, str) or len(base) != 64 or any(c not in "0123456789abcdef" for c in base):
            issues.append(ValidationIssue(
                "INVALID_DELTA_BASE", "Delta requires a base_manifest_sha256 from the last accepted import.",
                "manifest.json",
            ))

    sessions = manifest.get("sessions")
    if not isinstance(sessions, dict) or not sessions:
        issues.append(
            ValidationIssue(
                code="INVALID_SESSIONS_INVENTORY",
                message="manifest.json 'sessions' must be a non-empty object.",
                location="manifest.json",
            )
        )
        return None, issues

    summary = manifest.get("summary")
    if isinstance(summary, dict):
        inc = summary.get("incomplete_sessions", 0)
        failed = summary.get("failed_sessions", 0)
        if inc:
            issues.append(
                ValidationIssue(
                    code="INCOMPLETE_SESSIONS_IN_SUMMARY",
                    message=f"Export summary reports {inc} incomplete session(s).",
                    location="manifest.json#summary",
                )
            )
        if failed:
            issues.append(
                ValidationIssue(
                    code="FAILED_SESSIONS_IN_SUMMARY",
                    message=f"Export summary reports {failed} failed session(s).",
                    location="manifest.json#summary",
                )
            )
        exported_count = summary.get("exported_sessions")
        if exported_count is not None and exported_count != len(sessions):
            issues.append(
                ValidationIssue(
                    code="SESSION_COUNT_MISMATCH",
                    message=f"summary.exported_sessions ({exported_count}) does not match sessions inventory ({len(sessions)}).",
                    location="manifest.json#summary",
                )
            )

    # Validate session inventory & parent/subagent references first
    session_ids = set(sessions.keys())
    parent_count = 0
    subagent_count = 0
    total_artifacts = 0
    events_by_session: dict[str, list[dict[str, Any]]] = {}
    seen_event_ids: set[str] = set()
    total_events = 0

    for sid, smeta in sessions.items():
        loc = f"manifest.json#sessions.{sid}"
        if not isinstance(smeta, dict):
            issues.append(ValidationIssue("INVALID_SESSION_ENTRY", "Session entry must be an object.", loc))
            continue

        if smeta.get("session_id") != sid:
            issues.append(
                ValidationIssue(
                    "SESSION_ID_MISMATCH",
                    f"Session key '{sid}' does not match session_id {smeta.get('session_id')!r}.",
                    loc,
                )
            )

        if smeta.get("status") != "EXPORTED":
            issues.append(
                ValidationIssue(
                    "SESSION_NOT_EXPORTED",
                    f"Session '{sid}' has status {smeta.get('status')!r}, expected 'EXPORTED'.",
                    loc,
                )
            )

        corrupted = smeta.get("corrupted_line_count", 0)
        if corrupted:
            issues.append(
                ValidationIssue(
                    "CORRUPTED_LINES_REPORTED",
                    f"Session '{sid}' reports {corrupted} corrupted line(s).",
                    loc,
                )
            )

        is_subagent = bool(smeta.get("is_subagent", False))
        parent_id = smeta.get("parent_conversation_id")
        if is_subagent:
            subagent_count += 1
            if not isinstance(parent_id, str) or not parent_id.strip():
                issues.append(
                    ValidationIssue(
                        "MISSING_PARENT_CONVERSATION_ID",
                        f"Subagent session '{sid}' is missing parent_conversation_id.",
                        loc,
                    )
                )
        else:
            parent_count += 1

        if parent_id is not None:
            if not isinstance(parent_id, str) or not parent_id.strip():
                issues.append(ValidationIssue(
                    "INVALID_SESSION_PARENT", f"Session '{sid}' has an invalid parent ID.", "manifest.json"
                ))
            elif parent_id == sid:
                issues.append(
                    ValidationIssue(
                        "SELF_PARENT_REFERENCE",
                        f"Session '{sid}' references itself as parent_conversation_id.",
                        loc,
                    )
                )
            elif parent_id not in session_ids and import_scope == "full":
                issues.append(
                    ValidationIssue(
                        "UNKNOWN_PARENT_CONVERSATION_ID",
                        f"Session '{sid}' references missing parent_conversation_id '{parent_id}'.",
                        loc,
                    )
                )

        artifacts = smeta.get("artifacts") or []
        if not isinstance(artifacts, list):
            issues.append(ValidationIssue("INVALID_ARTIFACTS", "artifacts must be a list.", loc))
        else:
            for idx, art in enumerate(artifacts):
                if not isinstance(art, dict) or not art.get("rel_path") or not art.get("sha256"):
                    issues.append(
                        ValidationIssue(
                            "INVALID_ARTIFACT_ENTRY",
                            f"Artifact #{idx} in session '{sid}' must include rel_path and sha256.",
                            f"{loc}.artifacts[{idx}]",
                        )
                    )
            total_artifacts += len(artifacts)

        export_rel = smeta.get("export_file")
        if not isinstance(export_rel, str) or not export_rel.strip():
            issues.append(ValidationIssue("MISSING_EXPORT_FILE", "export_file is missing.", loc))
            continue

        export_file_path = _resolve_safe_path(export_dir, export_rel)
        if export_file_path is None:
            issues.append(
                ValidationIssue(
                    "UNSAFE_EXPORT_FILE_PATH",
                    f"export_file path '{export_rel}' escapes the export directory.",
                    loc,
                )
            )
            continue

        if not export_file_path.is_file():
            issues.append(
                ValidationIssue(
                    "EXPORT_FILE_MISSING",
                    f"Export file does not exist: {export_rel}",
                    str(export_file_path),
                )
            )
            continue

        expected_size = smeta.get("export_file_size_bytes")
        expected_sha = smeta.get("export_file_sha256")
        digest = hashlib.sha256()
        actual_size = 0

        # Parse and validate JSONL events
        session_events: list[dict[str, Any]] = []
        last_seq = 0
        try:
            with export_file_path.open("rb") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    digest.update(raw_line)
                    actual_size += len(raw_line)
                    stripped = raw_line.decode("utf-8").rstrip("\r\n")
                    if not stripped:
                        issues.append(
                            ValidationIssue(
                                "EMPTY_JSONL_LINE",
                                f"Blank line at {export_rel}:{line_no}.",
                                f"{export_rel}#L{line_no}",
                            )
                        )
                        continue
                    try:
                        event = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        issues.append(
                            ValidationIssue(
                                "INVALID_JSONL_SYNTAX",
                                f"Invalid JSON at {export_rel}:{line_no}: {exc}",
                                f"{export_rel}#L{line_no}",
                            )
                        )
                        continue

                    if not isinstance(event, dict):
                        issues.append(
                            ValidationIssue(
                                "EVENT_NOT_OBJECT",
                                f"Event at {export_rel}:{line_no} must be a JSON object.",
                                f"{export_rel}#L{line_no}",
                            )
                        )
                        continue

                    ev_loc = f"{export_rel}#L{line_no}"
                    event_id = event.get("event_id")
                    if not isinstance(event_id, str) or not event_id.strip():
                        issues.append(ValidationIssue("MISSING_EVENT_ID", "event_id is missing.", ev_loc))
                    elif event_id in seen_event_ids:
                        issues.append(
                            ValidationIssue("DUPLICATE_EVENT_ID", f"Duplicate event_id '{event_id}'.", ev_loc)
                        )
                    else:
                        seen_event_ids.add(event_id)

                    if event.get("conversation_id") != sid:
                        issues.append(
                            ValidationIssue(
                                "EVENT_CONVERSATION_MISMATCH",
                                f"Event conversation_id {event.get('conversation_id')!r} != session '{sid}'.",
                                ev_loc,
                            )
                        )

                    if event.get("project_id") and project_id and event.get("project_id") != project_id:
                        issues.append(
                            ValidationIssue(
                                "EVENT_PROJECT_MISMATCH",
                                f"Event project_id {event.get('project_id')!r} != manifest '{project_id}'.",
                                ev_loc,
                            )
                        )

                    seq = event.get("sequence_number")
                    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
                        issues.append(
                            ValidationIssue(
                                "INVALID_SEQUENCE_NUMBER",
                                f"sequence_number must be a positive integer, got {seq!r}.",
                                ev_loc,
                            )
                        )
                    elif seq <= last_seq:
                        issues.append(
                            ValidationIssue(
                                "NON_INCREASING_SEQUENCE",
                                f"sequence_number {seq} is not strictly greater than previous {last_seq}.",
                                ev_loc,
                            )
                        )
                    else:
                        last_seq = seq

                    for req_field in ("original_type", "role", "content_type", "source_reference"):
                        val = event.get(req_field)
                        if not isinstance(val, str) or not val.strip():
                            issues.append(
                                ValidationIssue(
                                    f"MISSING_{req_field.upper()}",
                                    f"Required field '{req_field}' is missing or empty.",
                                    ev_loc,
                                )
                            )

                    ev_parent = event.get("parent_conversation_id")
                    if ev_parent != parent_id:
                        issues.append(
                            ValidationIssue(
                                "EVENT_PARENT_MISMATCH",
                                f"Event parent_conversation_id {ev_parent!r} != session parent {parent_id!r}.",
                                ev_loc,
                            )
                        )

                    session_events.append(event)
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(
                ValidationIssue(
                    "EXPORT_FILE_READ_ERROR",
                    f"Unable to read '{export_rel}': {exc}",
                    export_rel,
                )
            )
            continue

        if expected_size is not None and actual_size != expected_size:
            issues.append(ValidationIssue(
                "EXPORT_FILE_SIZE_MISMATCH",
                f"Size mismatch for '{export_rel}': expected {expected_size}, got {actual_size}.",
                export_rel,
            ))
        actual_sha = digest.hexdigest()
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.lower():
            issues.append(ValidationIssue(
                "EXPORT_FILE_SHA256_MISMATCH",
                f"SHA-256 mismatch for '{export_rel}': expected {expected_sha}, got {actual_sha}.",
                export_rel,
            ))

        expected_events = smeta.get("event_count")
        if expected_events is not None and len(session_events) != expected_events:
            issues.append(
                ValidationIssue(
                    "SESSION_EVENT_COUNT_MISMATCH",
                    f"Session '{sid}' event count mismatch: manifest={expected_events}, parsed={len(session_events)}.",
                    export_rel,
                )
            )

        events_by_session[sid] = session_events
        total_events += len(session_events)

    if isinstance(summary, dict):
        expected_total = summary.get("total_events_exported")
        if expected_total is not None and total_events != expected_total:
            issues.append(
                ValidationIssue(
                    "TOTAL_EVENT_COUNT_MISMATCH",
                    f"Total event count mismatch: manifest summary={expected_total}, parsed={total_events}.",
                    "manifest.json#summary",
                )
            )

    if issues:
        return None, issues

    return (
        ValidatedExport(
            export_dir=export_dir,
            manifest_sha256=manifest_sha256,
            manifest=manifest,
            project_id=project_id,
            project_name=project_name,
            import_scope=import_scope,
            sessions=sessions,
            events_by_session=events_by_session,
            total_events=total_events,
            total_artifacts=total_artifacts,
            parent_count=parent_count,
            subagent_count=subagent_count,
        ),
        [],
    )


def _record_failed_import(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    source_path: str,
    issues: list[ValidationIssue],
    manifest_sha256: str = "",
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO import_runs (
                project_id, source_path, manifest_sha256, imported_at, status, error_report_json
            ) VALUES (?, ?, ?, ?, 'FAILED', ?)
            """,
            (
                project_id or "<unknown>",
                source_path,
                manifest_sha256 or None,
                now,
                json.dumps([i.to_dict() for i in issues], ensure_ascii=False),
            ),
        )


def _archive_conversation(
    conn: sqlite3.Connection,
    project_id: str,
    conversation_id: str,
    superseding_manifest_hash: str,
    archived_at: str,
) -> None:
    """Retain the previous local source rows before replacing or withdrawing them."""
    key = (project_id, conversation_id)
    conversation = conn.execute(
        "SELECT * FROM conversations WHERE project_id = ? AND conversation_id = ?", key
    ).fetchone()
    events = conn.execute(
        "SELECT * FROM conversation_events WHERE project_id = ? AND conversation_id = ? ORDER BY sequence_number",
        key,
    )
    artifacts = conn.execute(
        "SELECT * FROM session_artifacts WHERE project_id = ? AND conversation_id = ? ORDER BY rel_path", key
    )
    snapshot = {
        "conversation": dict(conversation),
        "events": [dict(event) for event in events],
        "artifacts": [dict(artifact) for artifact in artifacts],
    }
    conn.execute(
        """
        INSERT INTO archived_conversations (
            project_id, conversation_id, superseded_by_manifest_hash, archived_at, snapshot_json
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (*key, superseding_manifest_hash, archived_at, json.dumps(snapshot, ensure_ascii=False)),
    )


def import_pka_export(
    db_path: Path,
    export_dir: Path,
    *,
    _before_commit_hook: Any | None = None,
) -> ImportResult:
    """Validate and transactionally import a PKA export into Story's SQLite DB."""
    init_db(db_path)
    export_dir = Path(export_dir)
    validated, issues = validate_pka_export(export_dir)

    conn = get_connection(db_path)
    try:
        if issues or validated is None:
            fallback_pid = "<unknown>"
            manifest_sha = ""
            manifest_path = export_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    manifest_sha = sha256_file(manifest_path)
                    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("project_id"), str):
                        fallback_pid = raw["project_id"]
                except Exception:
                    pass
            _record_failed_import(
                conn,
                project_id=fallback_pid,
                source_path=str(export_dir),
                issues=issues,
                manifest_sha256=manifest_sha,
            )
            return ImportResult(
                status="FAILED",
                project_id=fallback_pid,
                manifest_sha256=manifest_sha,
                issues=issues,
                message=f"Validation failed with {len(issues)} issue(s).",
            )

        now = datetime.now(timezone.utc).isoformat()
        manifest = validated.manifest
        conn.execute("BEGIN IMMEDIATE")
        existing_project = conn.execute(
            "SELECT latest_manifest_hash, latest_import_status FROM projects WHERE project_id = ?",
            (validated.project_id,),
        ).fetchone()

        if (
            existing_project is not None
            and existing_project["latest_manifest_hash"] == validated.manifest_sha256
            and existing_project["latest_import_status"] == "SUCCESS"
        ):
            with conn:
                conn.execute(
                    """
                    INSERT INTO import_runs (
                        project_id, source_path, manifest_version, schema_version, exporter_version,
                        manifest_sha256, exported_at, imported_at, status,
                        conversation_count, parent_count, subagent_count, event_count, artifact_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'SKIPPED_UNCHANGED', ?, ?, ?, ?, ?)
                    """,
                    (
                        validated.project_id,
                        str(validated.export_dir),
                        manifest.get("manifest_version"),
                        manifest.get("schema_version"),
                        manifest.get("exporter_version"),
                        validated.manifest_sha256,
                        manifest.get("exported_at"),
                        now,
                        len(validated.sessions),
                        validated.parent_count,
                        validated.subagent_count,
                        validated.total_events,
                        validated.total_artifacts,
                    ),
                )
            return ImportResult(
                status="SKIPPED_UNCHANGED",
                project_id=validated.project_id,
                project_name=validated.project_name,
                manifest_sha256=validated.manifest_sha256,
                conversation_count=len(validated.sessions),
                parent_count=validated.parent_count,
                subagent_count=validated.subagent_count,
                event_count=validated.total_events,
                artifact_count=validated.total_artifacts,
                replaced_conversations=0,
                message="Export manifest SHA-256 is unchanged; skipped duplicate import.",
            )

        replaced_count = 0
        try:
            if validated.import_scope == "delta" and (
                existing_project is None
                or existing_project["latest_manifest_hash"] != manifest["base_manifest_sha256"]
            ):
                raise ValueError("Delta base does not match the latest accepted project import.")
            if existing_project is None:
                conn.execute(
                    """
                    INSERT INTO projects (
                        project_id, project_name, latest_manifest_hash, latest_import_status,
                        latest_imported_at, latest_exported_at, created_at, updated_at, extra_fields_json
                    ) VALUES (?, ?, ?, 'SUCCESS', ?, ?, ?, ?, ?)
                    """,
                    (
                        validated.project_id,
                        validated.project_name,
                        validated.manifest_sha256,
                        now,
                        manifest.get("exported_at"),
                        now,
                        now,
                        _extra_fields(manifest, KNOWN_MANIFEST_KEYS),
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE projects
                    SET project_name = ?,
                        latest_manifest_hash = ?,
                        latest_import_status = 'SUCCESS',
                        latest_imported_at = ?,
                        latest_exported_at = ?,
                        updated_at = ?,
                        extra_fields_json = ?
                    WHERE project_id = ?
                    """,
                    (
                        validated.project_name,
                        validated.manifest_sha256,
                        now,
                        manifest.get("exported_at"),
                        now,
                        _extra_fields(manifest, KNOWN_MANIFEST_KEYS),
                        validated.project_id,
                    ),
                )

            existing_convs = {
                row["conversation_id"]: row["export_file_sha256"]
                for row in conn.execute(
                    "SELECT conversation_id, export_file_sha256 FROM conversations WHERE project_id = ?",
                    (validated.project_id,),
                ).fetchall()
            }

            incoming_ids = set(validated.sessions)
            removed_ids = set()
            if validated.import_scope == "full":
                removed_ids = set(existing_convs) - incoming_ids
            retained_ids = (set(existing_convs) - removed_ids) | incoming_ids
            for sid, smeta in validated.sessions.items():
                parent_id = smeta.get("parent_conversation_id")
                if parent_id is not None and parent_id not in retained_ids:
                    raise ValueError(f"Session '{sid}' references missing project parent '{parent_id}'.")

            for removed_id in removed_ids:
                _archive_conversation(conn, validated.project_id, removed_id, validated.manifest_sha256, now)
                conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (removed_id,))

            for sid, smeta in validated.sessions.items():
                new_sha = smeta["export_file_sha256"]
                events_unchanged = sid in existing_convs and existing_convs[sid] == new_sha

                if sid in existing_convs and not events_unchanged:
                    _archive_conversation(conn, validated.project_id, sid, validated.manifest_sha256, now)
                    conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (sid,))
                    replaced_count += 1

                metadata_update = ""
                if events_unchanged:
                    metadata_update = """
                    ON CONFLICT(conversation_id) DO UPDATE SET
                        parent_conversation_id = excluded.parent_conversation_id,
                        is_subagent = excluded.is_subagent,
                        title = excluded.title,
                        last_modified_time = excluded.last_modified_time,
                        status = excluded.status,
                        source_transcript = excluded.source_transcript,
                        is_truncated_source = excluded.is_truncated_source,
                        source_transcript_sha256 = excluded.source_transcript_sha256,
                        source_metadata_sha256 = excluded.source_metadata_sha256,
                        source_checksums_sha256 = excluded.source_checksums_sha256,
                        export_file = excluded.export_file,
                        export_file_size_bytes = excluded.export_file_size_bytes,
                        corrupted_line_count = excluded.corrupted_line_count,
                        schema_version = excluded.schema_version,
                        exporter_version = excluded.exporter_version,
                        extra_fields_json = excluded.extra_fields_json
                    """
                    conn.execute("DELETE FROM session_artifacts WHERE conversation_id = ?", (sid,))

                conn.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, project_id, parent_conversation_id, is_subagent,
                        title, last_modified_time, status, source_transcript, is_truncated_source,
                        source_transcript_sha256, source_metadata_sha256, source_checksums_sha256,
                        export_file, export_file_sha256, export_file_size_bytes, event_count,
                        corrupted_line_count, schema_version, exporter_version, extra_fields_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """ + metadata_update,
                    (
                        sid,
                        validated.project_id,
                        smeta.get("parent_conversation_id"),
                        1 if smeta.get("is_subagent") else 0,
                        smeta.get("title") or "",
                        smeta.get("last_modified_time"),
                        smeta["status"],
                        smeta.get("source_transcript"),
                        1 if smeta.get("is_truncated_source") else 0,
                        smeta.get("source_transcript_sha256"),
                        smeta.get("source_metadata_sha256"),
                        smeta.get("source_checksums_sha256"),
                        smeta["export_file"],
                        new_sha,
                        smeta.get("export_file_size_bytes"),
                        len(validated.events_by_session[sid]),
                        smeta.get("corrupted_line_count", 0),
                        smeta.get("schema_version"),
                        smeta.get("exporter_version"),
                        _extra_fields(smeta, KNOWN_SESSION_KEYS),
                    ),
                )

                if not events_unchanged:
                    event_rows = [
                        (
                            ev["event_id"],
                            validated.project_id,
                            sid,
                            ev.get("parent_conversation_id"),
                            1 if ev.get("is_subagent") else 0,
                            ev["sequence_number"],
                            ev.get("source_line_number"),
                            ev.get("step_index"),
                            ev.get("timestamp"),
                            ev.get("timestamp_source"),
                            ev.get("source"),
                            ev["original_type"],
                            ev["role"],
                            ev["content_type"],
                            ev.get("classification_confidence"),
                            json.dumps(ev.get("content"), ensure_ascii=False),
                            json.dumps(ev.get("tool_calls") if ev.get("tool_calls") is not None else [], ensure_ascii=False),
                            ev.get("tool_name"),
                            1 if ev.get("has_thinking") else 0,
                            json.dumps(
                                ev.get("extra_metadata") if ev.get("extra_metadata") is not None else {},
                                ensure_ascii=False,
                            ),
                            ev["source_reference"],
                            ev.get("source_line_sha256"),
                            ev.get("content_hash"),
                            json.dumps(
                                ev.get("attachment_references") if ev.get("attachment_references") is not None else [],
                                ensure_ascii=False,
                            ),
                            json.dumps(ev.get("warnings") if ev.get("warnings") is not None else [], ensure_ascii=False),
                            _extra_fields(ev, KNOWN_EVENT_KEYS),
                        )
                        for ev in validated.events_by_session[sid]
                    ]
                    conn.executemany(
                        """
                        INSERT INTO conversation_events (
                            event_id, project_id, conversation_id, parent_conversation_id, is_subagent,
                            sequence_number, source_line_number, step_index, timestamp, timestamp_source,
                            source, original_type, role, content_type, classification_confidence,
                            content_json, tool_calls_json, tool_name, has_thinking, extra_metadata_json,
                            source_reference, source_line_sha256, content_hash,
                            attachment_references_json, warnings_json, extra_fields_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        event_rows,
                    )

                artifact_rows = [
                    (
                        validated.project_id,
                        sid,
                        art["rel_path"],
                        art["sha256"],
                        art.get("size_bytes"),
                        _extra_fields(art, KNOWN_ARTIFACT_KEYS),
                    )
                    for art in (smeta.get("artifacts") or [])
                ]
                if artifact_rows:
                    conn.executemany(
                        """
                        INSERT INTO session_artifacts (
                            project_id, conversation_id, rel_path, sha256, size_bytes, extra_fields_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        artifact_rows,
                    )

            if _before_commit_hook is not None:
                _before_commit_hook(conn)

            conn.execute(
                """
                INSERT INTO import_runs (
                    project_id, source_path, manifest_version, schema_version, exporter_version,
                    manifest_sha256, exported_at, imported_at, status,
                    conversation_count, parent_count, subagent_count, event_count, artifact_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'SUCCESS', ?, ?, ?, ?, ?)
                """,
                (
                    validated.project_id,
                    str(validated.export_dir),
                    manifest.get("manifest_version"),
                    manifest.get("schema_version"),
                    manifest.get("exporter_version"),
                    validated.manifest_sha256,
                    manifest.get("exported_at"),
                    now,
                    len(validated.sessions),
                    validated.parent_count,
                    validated.subagent_count,
                    validated.total_events,
                    validated.total_artifacts,
                ),
            )
            from story.telegram import enqueue_project_update

            enqueue_project_update(conn, validated.project_id, "imported", validated.manifest_sha256)
            conn.commit()
        except Exception as exc:
            conn.rollback()
            err_issue = ValidationIssue(
                code="IMPORT_TRANSACTION_FAILED",
                message=f"Import transaction rolled back: {exc}",
                location=str(validated.export_dir),
            )
            _record_failed_import(
                conn,
                project_id=validated.project_id,
                source_path=str(validated.export_dir),
                issues=[err_issue],
                manifest_sha256=validated.manifest_sha256,
            )
            return ImportResult(
                status="FAILED",
                project_id=validated.project_id,
                project_name=validated.project_name,
                manifest_sha256=validated.manifest_sha256,
                issues=[err_issue],
                message=err_issue.message,
            )

        return ImportResult(
            status="SUCCESS",
            project_id=validated.project_id,
            project_name=validated.project_name,
            manifest_sha256=validated.manifest_sha256,
            conversation_count=len(validated.sessions),
            parent_count=validated.parent_count,
            subagent_count=validated.subagent_count,
            event_count=validated.total_events,
            artifact_count=validated.total_artifacts,
            replaced_conversations=replaced_count,
            message="Import completed successfully.",
        )
    finally:
        conn.close()

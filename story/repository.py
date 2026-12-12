"""Read/query data access layer for Story."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from story.db import db_session, init_db


def list_projects(db_path: Path) -> list[dict[str, Any]]:
    """Return all imported projects with computed conversation, event, and activity counts."""
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.project_id,
                p.project_name,
                p.latest_manifest_hash,
                p.latest_import_status,
                p.latest_imported_at,
                p.latest_exported_at,
                p.storytelling_mode,
                COUNT(DISTINCT c.conversation_id) AS conversation_count,
                COALESCE(SUM(CASE WHEN c.is_subagent = 0 THEN 1 ELSE 0 END), 0) AS parent_count,
                COALESCE(SUM(CASE WHEN c.is_subagent = 1 THEN 1 ELSE 0 END), 0) AS subagent_count,
                COALESCE(SUM(c.event_count), 0) AS event_count,
                (
                    SELECT COUNT(*) FROM session_artifacts sa WHERE sa.project_id = p.project_id
                ) AS artifact_count,
                (
                    SELECT MAX(ce.timestamp) FROM conversation_events ce WHERE ce.project_id = p.project_id
                ) AS latest_activity
            FROM projects p
            LEFT JOIN conversations c ON c.project_id = p.project_id
            GROUP BY p.project_id
            ORDER BY p.latest_imported_at DESC, p.project_id ASC
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_project(db_path: Path, project_id: str) -> dict[str, Any] | None:
    """Return a single project summary or None if not found."""
    for project in list_projects(db_path):
        if project["project_id"] == project_id:
            return project
    return None


def list_import_runs(db_path: Path, project_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent import run records."""
    init_db(db_path)
    with db_session(db_path) as conn:
        if project_id:
            rows = conn.execute(
                """
                SELECT * FROM import_runs
                WHERE project_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM import_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["error_report"] = json.loads(item.pop("error_report_json") or "null")
            results.append(item)
        return results


def list_conversations(db_path: Path, project_id: str) -> list[dict[str, Any]]:
    """Return all conversations for a project with timestamp bounds and child counts."""
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.conversation_id,
                c.project_id,
                c.parent_conversation_id,
                c.is_subagent,
                c.title,
                c.last_modified_time,
                c.status,
                c.event_count,
                c.export_file,
                c.export_file_sha256,
                MIN(ce.timestamp) AS first_timestamp,
                MAX(ce.timestamp) AS last_timestamp,
                (
                    SELECT COUNT(*) FROM session_artifacts sa WHERE sa.conversation_id = c.conversation_id
                ) AS artifact_count,
                (
                    SELECT COUNT(*) FROM conversations child WHERE child.parent_conversation_id = c.conversation_id
                ) AS child_count
            FROM conversations c
            LEFT JOIN conversation_events ce ON ce.conversation_id = c.conversation_id
            WHERE c.project_id = ?
            GROUP BY c.conversation_id
            ORDER BY c.is_subagent ASC, COALESCE(MIN(ce.timestamp), c.last_modified_time) ASC, c.conversation_id ASC
            """,
            (project_id,),
        ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["is_subagent"] = bool(item["is_subagent"])
            items.append(item)
        return items


def get_conversation(db_path: Path, conversation_id: str) -> dict[str, Any] | None:
    """Return metadata, parent/child links, and artifacts for a conversation."""
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                c.*,
                p.project_name,
                MIN(ce.timestamp) AS first_timestamp,
                MAX(ce.timestamp) AS last_timestamp
            FROM conversations c
            JOIN projects p ON p.project_id = c.project_id
            LEFT JOIN conversation_events ce ON ce.conversation_id = c.conversation_id
            WHERE c.conversation_id = ?
            GROUP BY c.conversation_id
            """,
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None

        conv = dict(row)
        conv["is_subagent"] = bool(conv["is_subagent"])
        conv["is_truncated_source"] = bool(conv["is_truncated_source"])
        conv["extra_fields"] = json.loads(conv.pop("extra_fields_json") or "{}")

        children = conn.execute(
            """
            SELECT conversation_id, title, event_count, last_modified_time
            FROM conversations
            WHERE parent_conversation_id = ?
            ORDER BY last_modified_time ASC, conversation_id ASC
            """,
            (conversation_id,),
        ).fetchall()
        conv["children"] = [dict(c) for c in children]

        if conv["parent_conversation_id"]:
            parent = conn.execute(
                "SELECT conversation_id, title FROM conversations WHERE conversation_id = ?",
                (conv["parent_conversation_id"],),
            ).fetchone()
            conv["parent"] = dict(parent) if parent else None
        else:
            conv["parent"] = None

        artifacts = conn.execute(
            """
            SELECT rel_path, sha256, size_bytes, extra_fields_json
            FROM session_artifacts
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
        conv["artifacts"] = [
            {
                "rel_path": a["rel_path"],
                "sha256": a["sha256"],
                "size_bytes": a["size_bytes"],
                "extra_fields": json.loads(a["extra_fields_json"] or "{}"),
            }
            for a in artifacts
        ]
        return conv


def get_conversation_events(
    db_path: Path,
    conversation_id: str,
    *,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """Return paginated events for a conversation ordered by sequence_number."""
    init_db(db_path)
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    offset = (page - 1) * page_size

    with db_session(db_path) as conn:
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM conversation_events WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        total = total_row["cnt"] if total_row else 0

        rows = conn.execute(
            """
            SELECT *
            FROM conversation_events
            WHERE conversation_id = ?
            ORDER BY sequence_number ASC
            LIMIT ? OFFSET ?
            """,
            (conversation_id, page_size, offset),
        ).fetchall()

        events = []
        for row in rows:
            content = json.loads(row["content_json"])
            tool_calls = json.loads(row["tool_calls_json"])
            warnings = json.loads(row["warnings_json"])
            attachments = json.loads(row["attachment_references_json"])
            extra_metadata = json.loads(row["extra_metadata_json"])
            extra_fields = json.loads(row["extra_fields_json"])

            is_ambiguous = (
                row["classification_confidence"] != "high"
                or row["role"] == "unknown"
                or row["original_type"] == "GENERIC"
                or bool(warnings)
            )
            events.append(
                {
                    "id": row["id"],
                    "event_id": row["event_id"],
                    "project_id": row["project_id"],
                    "conversation_id": row["conversation_id"],
                    "parent_conversation_id": row["parent_conversation_id"],
                    "is_subagent": bool(row["is_subagent"]),
                    "sequence_number": row["sequence_number"],
                    "source_line_number": row["source_line_number"],
                    "step_index": row["step_index"],
                    "timestamp": row["timestamp"],
                    "timestamp_source": row["timestamp_source"],
                    "source": row["source"],
                    "original_type": row["original_type"],
                    "role": row["role"],
                    "content_type": row["content_type"],
                    "classification_confidence": row["classification_confidence"],
                    "content": content,
                    "is_structured_content": isinstance(content, (dict, list)),
                    "tool_calls": tool_calls,
                    "tool_name": row["tool_name"],
                    "has_thinking": bool(row["has_thinking"]),
                    "extra_metadata": extra_metadata,
                    "source_reference": row["source_reference"],
                    "source_line_sha256": row["source_line_sha256"],
                    "content_hash": row["content_hash"],
                    "attachment_references": attachments,
                    "warnings": warnings,
                    "extra_fields": extra_fields,
                    "is_ambiguous": is_ambiguous,
                }
            )

        total_pages = max(1, (total + page_size - 1) // page_size)
        return {
            "events": events,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
        }


def set_project_storytelling_mode(db_path: Path, project_id: str, mode: str) -> dict[str, Any] | None:
    """Update storytelling_mode ('retrospective' or 'live') for a project."""
    if mode not in {"retrospective", "live"}:
        raise ValueError(f"Invalid storytelling_mode: {mode!r}")
    init_db(db_path)
    with db_session(db_path) as conn:
        with conn:
            cur = conn.execute(
                "UPDATE projects SET storytelling_mode = ? WHERE project_id = ?",
                (mode, project_id),
            )
            if cur.rowcount == 0:
                return None
    return get_project(db_path, project_id)


def list_analysis_runs(
    db_path: Path,
    project_id: str,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recent analysis run records for a project."""
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM analysis_runs
            WHERE project_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (project_id, limit),
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["warnings"] = json.loads(item.pop("warnings_json") or "[]")
            results.append(item)
        return results


def get_analysis_summary(db_path: Path, project_id: str) -> dict[str, Any]:
    """Return aggregate classification, episode, and candidate statistics for a project."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cat_rows = conn.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM work_events
            WHERE project_id = ?
            GROUP BY category
            ORDER BY cnt DESC, category ASC
            """,
            (project_id,),
        ).fetchall()
        subtype_rows = conn.execute(
            """
            SELECT inferred_subtype, COUNT(*) AS cnt
            FROM work_events
            WHERE project_id = ? AND inferred_subtype IS NOT NULL
            GROUP BY inferred_subtype
            ORDER BY cnt DESC, inferred_subtype ASC
            """,
            (project_id,),
        ).fetchall()
        ep_rows = conn.execute(
            """
            SELECT episode_type, COUNT(*) AS cnt
            FROM development_episodes
            WHERE project_id = ?
            GROUP BY episode_type
            ORDER BY cnt DESC, episode_type ASC
            """,
            (project_id,),
        ).fetchall()
        cand_rows = conn.execute(
            """
            SELECT candidate_type, COUNT(*) AS cnt
            FROM story_candidates
            WHERE project_id = ?
            GROUP BY candidate_type
            ORDER BY cnt DESC, candidate_type ASC
            """,
            (project_id,),
        ).fetchall()
        status_rows = conn.execute(
            """
            SELECT claim_status, COUNT(*) AS cnt
            FROM story_candidates
            WHERE project_id = ?
            GROUP BY claim_status
            ORDER BY cnt DESC, claim_status ASC
            """,
            (project_id,),
        ).fetchall()
        ambiguous_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM work_events WHERE project_id = ? AND is_ambiguous = 1",
            (project_id,),
        ).fetchone()
        runs = list_analysis_runs(db_path, project_id, limit=10)
        latest_success = next((r for r in runs if r["status"] == "SUCCESS"), None)

        return {
            "latest_run": runs[0] if runs else None,
            "latest_success_run": latest_success,
            "runs": runs,
            "category_counts": {r["category"]: r["cnt"] for r in cat_rows},
            "inferred_subtype_counts": {r["inferred_subtype"]: r["cnt"] for r in subtype_rows},
            "episode_type_counts": {r["episode_type"]: r["cnt"] for r in ep_rows},
            "candidate_type_counts": {r["candidate_type"]: r["cnt"] for r in cand_rows},
            "claim_status_counts": {r["claim_status"]: r["cnt"] for r in status_rows},
            "ambiguous_event_count": ambiguous_row["cnt"] if ambiguous_row else 0,
            "total_work_events": sum(r["cnt"] for r in cat_rows),
            "total_episodes": sum(r["cnt"] for r in ep_rows),
            "total_candidates": sum(r["cnt"] for r in cand_rows),
        }


def get_project_timeline(
    db_path: Path,
    project_id: str,
    *,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """Return paginated project-level chronological timeline of development episodes.

    Unknown-timestamp episodes are preserved at the end with timestamp_known=False.
    Concurrent episodes across different conversations sharing an identical
    start_timestamp are flagged with has_concurrent_siblings=True.
    """
    init_db(db_path)
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    offset = (page - 1) * page_size

    with db_session(db_path) as conn:
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM development_episodes WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        total = total_row["cnt"] if total_row else 0

        ts_collisions = {
            r["start_timestamp"]
            for r in conn.execute(
                """
                SELECT start_timestamp
                FROM development_episodes
                WHERE project_id = ? AND timestamp_known = 1 AND start_timestamp IS NOT NULL
                GROUP BY start_timestamp
                HAVING COUNT(DISTINCT conversation_id) > 1
                """,
                (project_id,),
            ).fetchall()
        }

        rows = conn.execute(
            """
            SELECT
                ep.*,
                c.title AS conversation_title
            FROM development_episodes ep
            JOIN conversations c ON c.conversation_id = ep.conversation_id
            WHERE ep.project_id = ?
            ORDER BY
                ep.timestamp_known DESC,
                ep.start_timestamp ASC,
                ep.is_subagent ASC,
                ep.conversation_id ASC,
                ep.first_sequence_number ASC
            LIMIT ? OFFSET ?
            """,
            (project_id, page_size, offset),
        ).fetchall()

        episodes = []
        for row in rows:
            item = dict(row)
            item["is_subagent"] = bool(item["is_subagent"])
            item["timestamp_known"] = bool(item["timestamp_known"])
            item["source_event_ids"] = json.loads(item.pop("source_event_ids_json") or "[]")
            item["category_counts"] = json.loads(item.pop("category_counts_json") or "{}")
            item["has_concurrent_siblings"] = (
                item["timestamp_known"] and item["start_timestamp"] in ts_collisions
            )
            episodes.append(item)

        total_pages = max(1, (total + page_size - 1) // page_size)
        return {
            "episodes": episodes,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
        }


def list_story_candidates(
    db_path: Path,
    project_id: str,
    *,
    page: int = 1,
    page_size: int = 50,
    candidate_type: str | None = None,
    claim_status: str | None = None,
) -> dict[str, Any]:
    """Return paginated story candidates for a project."""
    init_db(db_path)
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    offset = (page - 1) * page_size

    where_clauses = ["sc.project_id = ?"]
    params: list[Any] = [project_id]
    if candidate_type:
        where_clauses.append("sc.candidate_type = ?")
        params.append(candidate_type)
    if claim_status:
        where_clauses.append("sc.claim_status = ?")
        params.append(claim_status)
    where_sql = " AND ".join(where_clauses)

    with db_session(db_path) as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM story_candidates sc WHERE {where_sql}",
            params,
        ).fetchone()
        total = total_row["cnt"] if total_row else 0

        rows = conn.execute(
            f"""
            SELECT
                sc.*,
                (
                    SELECT COUNT(*) FROM story_candidate_evidence sce WHERE sce.candidate_id = sc.candidate_id
                ) AS evidence_count
            FROM story_candidates sc
            WHERE {where_sql}
            ORDER BY
                CASE WHEN sc.start_timestamp IS NULL THEN 1 ELSE 0 END ASC,
                sc.start_timestamp ASC,
                sc.id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()

        candidates = []
        for row in rows:
            item = dict(row)
            item["conversation_ids"] = json.loads(item.pop("conversation_ids_json") or "[]")
            item["episode_ids"] = json.loads(item.pop("episode_ids_json") or "[]")
            item["unresolved_questions"] = json.loads(item.pop("unresolved_questions_json") or "[]")
            candidates.append(item)

        total_pages = max(1, (total + page_size - 1) // page_size)
        return {
            "candidates": candidates,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
        }


def get_candidate_detail(db_path: Path, candidate_id: str) -> dict[str, Any] | None:
    """Return a single story candidate with full traceable evidence records."""
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT sc.*, p.project_name
            FROM story_candidates sc
            JOIN projects p ON p.project_id = sc.project_id
            WHERE sc.candidate_id = ?
            """,
            (candidate_id,),
        ).fetchone()
        if row is None:
            return None

        cand = dict(row)
        cand["conversation_ids"] = json.loads(cand.pop("conversation_ids_json") or "[]")
        cand["episode_ids"] = json.loads(cand.pop("episode_ids_json") or "[]")
        cand["unresolved_questions"] = json.loads(cand.pop("unresolved_questions_json") or "[]")

        ev_rows = conn.execute(
            """
            SELECT
                sce.*,
                ce.sequence_number,
                ce.timestamp,
                ce.timestamp_source,
                ce.original_type,
                ce.role AS original_role,
                ce.content_type AS original_content_type,
                ce.classification_confidence AS original_confidence,
                ce.content_json,
                ce.tool_calls_json,
                we.category AS work_category,
                we.inferred_subtype,
                we.classification_confidence AS work_confidence,
                we.is_ambiguous,
                c.title AS conversation_title,
                c.is_subagent,
                c.parent_conversation_id
            FROM story_candidate_evidence sce
            LEFT JOIN conversation_events ce ON ce.event_id = sce.source_event_id
            LEFT JOIN work_events we ON we.work_event_id = sce.work_event_id
            LEFT JOIN conversations c ON c.conversation_id = sce.conversation_id
            WHERE sce.candidate_id = ?
            ORDER BY sce.id ASC
            """,
            (candidate_id,),
        ).fetchall()

        evidence = []
        for er in ev_rows:
            item = dict(er)
            item["is_verified"] = bool(item["is_verified"])
            item["is_ambiguous"] = bool(item["is_ambiguous"]) if item["is_ambiguous"] is not None else False
            item["is_subagent"] = bool(item["is_subagent"]) if item["is_subagent"] is not None else False
            item["content"] = json.loads(item.pop("content_json") or "null")
            item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
            evidence.append(item)

        cand["evidence_references"] = evidence
        return cand


def get_episode_detail(
    db_path: Path,
    episode_id: str,
    *,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any] | None:
    """Return a single development episode with its paginated classified work events."""
    init_db(db_path)
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    offset = (page - 1) * page_size

    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT ep.*, c.title AS conversation_title, p.project_name
            FROM development_episodes ep
            JOIN conversations c ON c.conversation_id = ep.conversation_id
            JOIN projects p ON p.project_id = ep.project_id
            WHERE ep.episode_id = ?
            """,
            (episode_id,),
        ).fetchone()
        if row is None:
            return None

        ep = dict(row)
        ep["is_subagent"] = bool(ep["is_subagent"])
        ep["timestamp_known"] = bool(ep["timestamp_known"])
        ep["source_event_ids"] = json.loads(ep.pop("source_event_ids_json") or "[]")
        ep["category_counts"] = json.loads(ep.pop("category_counts_json") or "{}")

        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM work_events WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        total = total_row["cnt"] if total_row else 0

        we_rows = conn.execute(
            """
            SELECT
                we.*,
                ce.content_json,
                ce.tool_calls_json,
                ce.source_reference
            FROM work_events we
            JOIN conversation_events ce ON ce.event_id = we.source_event_id
            WHERE we.episode_id = ?
            ORDER BY we.sequence_number ASC
            LIMIT ? OFFSET ?
            """,
            (episode_id, page_size, offset),
        ).fetchall()

        events = []
        for wr in we_rows:
            item = dict(wr)
            item["is_subagent"] = bool(item["is_subagent"])
            item["timestamp_known"] = bool(item["timestamp_known"])
            item["is_ambiguous"] = bool(item["is_ambiguous"])
            item["is_claim_only"] = bool(item["is_claim_only"])
            item["content"] = json.loads(item.pop("content_json") or "null")
            item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
            events.append(item)

        ep["work_events"] = events
        ep["page"] = page
        ep["page_size"] = page_size
        ep["total_events"] = total
        ep["total_pages"] = max(1, (total + page_size - 1) // page_size)
        return ep

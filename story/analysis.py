"""Project-level deterministic analysis orchestrator for Story."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from story.candidates import discover_story_candidates
from story.classifier import ALGORITHM_VERSION, classify_event
from story.db import db_session, init_db
from story.episodes import DEFAULT_GAP_THRESHOLD_SECONDS, reconstruct_episodes


@dataclass
class AnalysisResult:
    run_id: str
    project_id: str
    status: str  # "SUCCESS" | "SKIPPED_UNCHANGED" | "FAILED"
    algorithm_version: str
    input_fingerprint: str
    gap_threshold_seconds: int
    event_count: int = 0
    work_event_count: int = 0
    episode_count: int = 0
    candidate_count: int = 0
    ambiguous_count: int = 0
    unresolved_count: int = 0
    duration_ms: int = 0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "project_id": self.project_id,
            "status": self.status,
            "algorithm_version": self.algorithm_version,
            "input_fingerprint": self.input_fingerprint,
            "gap_threshold_seconds": self.gap_threshold_seconds,
            "event_count": self.event_count,
            "work_event_count": self.work_event_count,
            "episode_count": self.episode_count,
            "candidate_count": self.candidate_count,
            "ambiguous_count": self.ambiguous_count,
            "unresolved_count": self.unresolved_count,
            "duration_ms": self.duration_ms,
            "message": self.message,
        }


def compute_project_fingerprint(
    conn: Any,
    project_id: str,
    *,
    algorithm_version: str = ALGORITHM_VERSION,
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS,
) -> str:
    """Compute a deterministic fingerprint of all source events & analysis settings."""
    convs = conn.execute(
        """
        SELECT conversation_id, export_file_sha256, event_count, title
        FROM conversations
        WHERE project_id = ?
        ORDER BY conversation_id ASC
        """,
        (project_id,),
    ).fetchall()

    ev_stats = conn.execute(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(MAX(id), 0) AS max_id,
            COALESCE(MIN(timestamp), '') AS min_ts,
            COALESCE(MAX(timestamp), '') AS max_ts
        FROM conversation_events
        WHERE project_id = ?
        """,
        (project_id,),
    ).fetchone()

    payload = {
        "algorithm_version": algorithm_version,
        "gap_threshold_seconds": gap_threshold_seconds,
        "conversations": [
            [r["conversation_id"], r["export_file_sha256"], r["event_count"], r["title"]]
            for r in convs
        ],
        "event_count": ev_stats["cnt"] if ev_stats else 0,
        "max_event_row_id": ev_stats["max_id"] if ev_stats else 0,
        "min_ts": ev_stats["min_ts"] if ev_stats else "",
        "max_ts": ev_stats["max_ts"] if ev_stats else "",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_project_analysis(
    db_path: Path,
    project_id: str,
    *,
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS,
    force: bool = False,
    algorithm_version: str = ALGORITHM_VERSION,
    before_commit: Callable[[sqlite3.Connection, str], None] | None = None,
) -> AnalysisResult:
    """Run deterministic classification, episode reconstruction, and candidate discovery."""
    init_db(db_path)
    started_perf = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    run_id = f"run-{uuid.uuid4().hex[:12]}"

    with db_session(db_path) as conn:
        proj = conn.execute(
            "SELECT project_id FROM projects WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        if proj is None:
            raise ValueError(f"Project '{project_id}' not found.")

        fingerprint = compute_project_fingerprint(
            conn,
            project_id,
            algorithm_version=algorithm_version,
            gap_threshold_seconds=gap_threshold_seconds,
        )

        if not force:
            latest_ok = conn.execute(
                """
                SELECT * FROM analysis_runs
                WHERE project_id = ? AND status = 'SUCCESS'
                ORDER BY id DESC
                LIMIT 1
                """,
                (project_id,),
            ).fetchone()
            if latest_ok is not None and latest_ok["input_fingerprint"] == fingerprint:
                duration_ms = int((time.perf_counter() - started_perf) * 1000)
                return AnalysisResult(
                    run_id=latest_ok["run_id"],
                    project_id=project_id,
                    status="SKIPPED_UNCHANGED",
                    algorithm_version=algorithm_version,
                    input_fingerprint=fingerprint,
                    gap_threshold_seconds=gap_threshold_seconds,
                    event_count=latest_ok["event_count"],
                    work_event_count=latest_ok["work_event_count"],
                    episode_count=latest_ok["episode_count"],
                    candidate_count=latest_ok["candidate_count"],
                    ambiguous_count=latest_ok["ambiguous_count"],
                    unresolved_count=latest_ok["unresolved_count"],
                    duration_ms=duration_ms,
                    message="Input fingerprint unchanged; reused existing analysis results.",
                )

        conv_rows = conn.execute(
            "SELECT conversation_id, title FROM conversations WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        conv_titles = {r["conversation_id"]: r["title"] for r in conv_rows}

        event_rows = conn.execute(
            """
            SELECT *
            FROM conversation_events
            WHERE project_id = ?
            ORDER BY conversation_id ASC, sequence_number ASC
            """,
            (project_id,),
        ).fetchall()

        try:
            source_refs: dict[str, str] = {}
            work_events = []
            for row in event_rows:
                row_dict = dict(row)
                source_refs[row_dict["event_id"]] = row_dict["source_reference"]
                work_events.append(classify_event(row_dict, algorithm_version=algorithm_version))

            episodes = reconstruct_episodes(
                work_events,
                conversation_titles=conv_titles,
                gap_threshold_seconds=gap_threshold_seconds,
                algorithm_version=algorithm_version,
            )

            we_to_ep: dict[str, str] = {}
            for ep in episodes:
                for we_id in ep.work_event_ids:
                    we_to_ep[we_id] = ep.episode_id

            candidates = discover_story_candidates(
                project_id,
                episodes,
                work_events,
                source_references=source_refs,
                conversation_titles=conv_titles,
                algorithm_version=algorithm_version,
            )

            ambiguous_count = sum(1 for we in work_events if we.is_ambiguous)
            unresolved_count = sum(1 for c in candidates if c.claim_status == "UNRESOLVED")
            completed_at = datetime.now(timezone.utc).isoformat()
            duration_ms = int((time.perf_counter() - started_perf) * 1000)

            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if compute_project_fingerprint(
                    conn, project_id, algorithm_version=algorithm_version,
                    gap_threshold_seconds=gap_threshold_seconds,
                ) != fingerprint:
                    raise RuntimeError("Project source changed during analysis. Run analysis again.")
                conn.execute("DELETE FROM story_candidate_evidence WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM story_candidates WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM development_episodes WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM work_events WHERE project_id = ?", (project_id,))

                conn.executemany(
                    """
                    INSERT INTO work_events (
                        work_event_id, project_id, conversation_id, parent_conversation_id,
                        is_subagent, source_event_id, sequence_number, timestamp,
                        timestamp_source, timestamp_known, original_type, original_role,
                        original_content_type, original_confidence, category,
                        inferred_subtype, classification_confidence, classification_reason,
                        evidence_type, is_ambiguous, is_claim_only, episode_id,
                        analysis_version, run_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            we.work_event_id,
                            we.project_id,
                            we.conversation_id,
                            we.parent_conversation_id,
                            1 if we.is_subagent else 0,
                            we.source_event_id,
                            we.sequence_number,
                            we.timestamp,
                            we.timestamp_source,
                            1 if we.timestamp_known else 0,
                            we.original_type,
                            we.original_role,
                            we.original_content_type,
                            we.original_confidence,
                            we.category,
                            we.inferred_subtype,
                            we.classification_confidence,
                            we.classification_reason,
                            we.evidence_type,
                            1 if we.is_ambiguous else 0,
                            1 if we.is_claim_only else 0,
                            we_to_ep.get(we.work_event_id),
                            algorithm_version,
                            run_id,
                        )
                        for we in work_events
                    ],
                )

                conn.executemany(
                    """
                    INSERT INTO development_episodes (
                        episode_id, project_id, conversation_id, parent_conversation_id,
                        is_subagent, episode_type, title, start_timestamp, end_timestamp,
                        timestamp_known, first_sequence_number, last_sequence_number,
                        event_count, source_event_ids_json, segmentation_reason,
                        classification_confidence, category_counts_json,
                        analysis_version, run_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            ep.episode_id,
                            ep.project_id,
                            ep.conversation_id,
                            ep.parent_conversation_id,
                            1 if ep.is_subagent else 0,
                            ep.episode_type,
                            ep.title,
                            ep.start_timestamp,
                            ep.end_timestamp,
                            1 if ep.timestamp_known else 0,
                            ep.first_sequence_number,
                            ep.last_sequence_number,
                            ep.event_count,
                            json.dumps(list(ep.source_event_ids)),
                            ep.segmentation_reason,
                            ep.classification_confidence,
                            json.dumps(ep.category_counts),
                            algorithm_version,
                            run_id,
                        )
                        for ep in episodes
                    ],
                )

                conn.executemany(
                    """
                    INSERT INTO story_candidates (
                        candidate_id, project_id, candidate_type, title, summary,
                        start_timestamp, end_timestamp, conversation_ids_json,
                        episode_ids_json, claim_status, confidence, review_status,
                        unresolved_questions_json, analysis_version, run_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.candidate_id,
                            c.project_id,
                            c.candidate_type,
                            c.title,
                            c.summary,
                            c.start_timestamp,
                            c.end_timestamp,
                            json.dumps(list(c.conversation_ids)),
                            json.dumps(list(c.episode_ids)),
                            c.claim_status,
                            c.confidence,
                            c.review_status,
                            json.dumps(list(c.unresolved_questions)),
                            c.analysis_version,
                            run_id,
                            completed_at,
                            completed_at,
                        )
                        for c in candidates
                    ],
                )

                evidence_rows = []
                for c in candidates:
                    for ev in c.evidence_references:
                        evidence_rows.append(
                            (
                                c.candidate_id,
                                c.project_id,
                                ev.source_event_id,
                                ev.work_event_id,
                                ev.episode_id,
                                ev.conversation_id,
                                ev.evidence_type,
                                ev.claim_text,
                                ev.support_role,
                                ev.source_reference,
                                1 if ev.is_verified else 0,
                            )
                        )

                conn.executemany(
                    """
                    INSERT INTO story_candidate_evidence (
                        candidate_id, project_id, source_event_id, work_event_id,
                        episode_id, conversation_id, evidence_type, claim_text,
                        support_role, source_reference, is_verified
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    evidence_rows,
                )

                conn.execute(
                    """
                    INSERT INTO analysis_runs (
                        run_id, project_id, algorithm_version, input_fingerprint,
                        gap_threshold_seconds, started_at, completed_at, status,
                        event_count, work_event_count, episode_count, candidate_count,
                        ambiguous_count, unresolved_count, duration_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        project_id,
                        algorithm_version,
                        fingerprint,
                        gap_threshold_seconds,
                        started_at,
                        completed_at,
                        "SUCCESS",
                        len(event_rows),
                        len(work_events),
                        len(episodes),
                        len(candidates),
                        ambiguous_count,
                        unresolved_count,
                        duration_ms,
                    ),
                )
                if before_commit is not None:
                    before_commit(conn, run_id)

            return AnalysisResult(
                run_id=run_id,
                project_id=project_id,
                status="SUCCESS",
                algorithm_version=algorithm_version,
                input_fingerprint=fingerprint,
                gap_threshold_seconds=gap_threshold_seconds,
                event_count=len(event_rows),
                work_event_count=len(work_events),
                episode_count=len(episodes),
                candidate_count=len(candidates),
                ambiguous_count=ambiguous_count,
                unresolved_count=unresolved_count,
                duration_ms=duration_ms,
                message="Analysis completed successfully.",
            )

        except Exception as exc:
            completed_at = datetime.now(timezone.utc).isoformat()
            duration_ms = int((time.perf_counter() - started_perf) * 1000)
            with conn:
                conn.execute(
                    """
                    INSERT INTO analysis_runs (
                        run_id, project_id, algorithm_version, input_fingerprint,
                        gap_threshold_seconds, started_at, completed_at, status,
                        event_count, duration_ms, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        project_id,
                        algorithm_version,
                        fingerprint,
                        gap_threshold_seconds,
                        started_at,
                        completed_at,
                        "FAILED",
                        len(event_rows),
                        duration_ms,
                        str(exc),
                    ),
                )
            return AnalysisResult(
                run_id=run_id,
                project_id=project_id,
                status="FAILED",
                algorithm_version=algorithm_version,
                input_fingerprint=fingerprint,
                gap_threshold_seconds=gap_threshold_seconds,
                event_count=len(event_rows),
                duration_ms=duration_ms,
                message=f"Analysis failed (previous successful analysis preserved): {exc}",
            )

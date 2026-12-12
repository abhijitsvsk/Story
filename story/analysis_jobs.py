"""Durable local jobs for deterministic analysis of an accepted import."""

from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

from story.analysis import run_project_analysis
from story.canonical import StoryConflict, StoryInputError, StoryNotFound
from story.db import db_session, init_db
from story.episodes import DEFAULT_GAP_THRESHOLD_SECONDS

MAX_ATTEMPTS = 3
LEASE_SECONDS = 300
SCHEDULE_REQUEST_PREFIX = "scheduled-analysis:"


def _job(conn, project_id, job_id):
    row = conn.execute(
        "SELECT * FROM story_analysis_jobs WHERE project_id = ? AND job_id = ?", (project_id, job_id)
    ).fetchone()
    if row is None:
        raise StoryNotFound("Analysis job not found.")
    return row


def _public(row):
    result = dict(row)
    del result["lease_token"]
    return result


def _manifest(conn, project_id):
    row = conn.execute("SELECT latest_manifest_hash FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    if row is None:
        raise StoryNotFound("Project not found.")
    return row["latest_manifest_hash"]


def enqueue_analysis(
    db_path: Path, project_id: str, request_key: str, manifest_sha256: str,
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS,
) -> dict:
    if request_key.startswith(SCHEDULE_REQUEST_PREFIX):
        raise StoryInputError("This request key prefix is reserved for scheduled analysis.")
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        current = _manifest(conn, project_id)
        existing = conn.execute(
            "SELECT * FROM story_analysis_jobs WHERE project_id = ? AND request_key = ?", (project_id, request_key)
        ).fetchone()
        if existing is not None:
            if (existing["manifest_sha256"], existing["gap_threshold_seconds"]) != (
                manifest_sha256, gap_threshold_seconds
            ):
                raise StoryConflict("Analysis request key already belongs to different inputs.")
            return _public(existing)
        if manifest_sha256 != current:
            raise StoryConflict("The source snapshot changed. Queue the current import.")
        job_id = uuid4().hex
        now = time()
        conn.execute(
            """
            INSERT INTO story_analysis_jobs
              (job_id, project_id, request_key, manifest_sha256, gap_threshold_seconds, status, available_at, created_at)
            VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (job_id, project_id, request_key, manifest_sha256, gap_threshold_seconds, now, now),
        )
        return _public(_job(conn, project_id, job_id))


def inspect_job(db_path: Path, project_id: str, job_id: str) -> dict:
    with db_session(db_path) as conn:
        return _public(_job(conn, project_id, job_id))


def cancel_job(db_path: Path, project_id: str, job_id: str) -> dict:
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _job(conn, project_id, job_id)
        if row["status"] == "cancelled":
            return _public(row)
        if row["status"] != "queued":
            raise StoryConflict("Only queued analysis jobs can be cancelled.")
        conn.execute(
            "UPDATE story_analysis_jobs SET status = 'cancelled', finished_at = ? WHERE job_id = ?",
            (time(), job_id),
        )
        return _public(_job(conn, project_id, job_id))


def _schedule(conn: sqlite3.Connection, project_id: str) -> dict | None:
    row = conn.execute(
        "SELECT * FROM story_analysis_schedules WHERE project_id = ?", (project_id,),
    ).fetchone()
    return {**dict(row), "enabled": row["next_due_at"] is not None} if row is not None else None


def inspect_schedule(db_path: Path, project_id: str) -> dict | None:
    with db_session(db_path) as conn:
        _manifest(conn, project_id)
        return _schedule(conn, project_id)


def set_schedule(
    db_path: Path, project_id: str, *, enabled: bool, interval_seconds: int,
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS,
) -> dict:
    if not 60 <= interval_seconds <= 604800 or gap_threshold_seconds < 1:
        raise StoryInputError("The interval must be one minute to seven days and the analysis gap must be positive.")
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _manifest(conn, project_id)
        current = _schedule(conn, project_id)
        if current and (current["enabled"], current["interval_seconds"], current["gap_threshold_seconds"]) == (
            enabled, interval_seconds, gap_threshold_seconds,
        ):
            return current
        conn.execute(
            """
            INSERT INTO story_analysis_schedules (project_id, interval_seconds, gap_threshold_seconds, next_due_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET interval_seconds = excluded.interval_seconds,
                gap_threshold_seconds = excluded.gap_threshold_seconds, next_due_at = excluded.next_due_at
            """,
            (project_id, interval_seconds, gap_threshold_seconds, time() if enabled else None),
        )
        return _schedule(conn, project_id)


def _enqueue_due_schedules(conn: sqlite3.Connection, now: float) -> None:
    due = conn.execute(
        """
        SELECT s.project_id, s.interval_seconds, s.gap_threshold_seconds, p.latest_manifest_hash,
            (SELECT MAX(i.id) FROM import_runs i
             WHERE i.project_id = s.project_id AND i.status = 'SUCCESS') AS import_id
        FROM story_analysis_schedules s JOIN projects p USING (project_id)
        WHERE s.next_due_at <= ?
        ORDER BY s.next_due_at, s.project_id
        """,
        (now,),
    ).fetchall()
    for schedule in due:
        if schedule["import_id"] is not None and schedule["latest_manifest_hash"]:
            request_key = (
                f"{SCHEDULE_REQUEST_PREFIX}{schedule['import_id']}:{schedule['gap_threshold_seconds']}"
            )
            conn.execute(
                """
                INSERT INTO story_analysis_jobs
                    (job_id, project_id, request_key, manifest_sha256, gap_threshold_seconds,
                     status, available_at, created_at)
                VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
                ON CONFLICT(project_id, request_key) DO NOTHING
                """,
                (uuid4().hex, schedule["project_id"], request_key, schedule["latest_manifest_hash"],
                 schedule["gap_threshold_seconds"], now, now),
            )
        conn.execute(
            "UPDATE story_analysis_schedules SET next_due_at = ?, last_tick_at = ? WHERE project_id = ?",
            (now + schedule["interval_seconds"], now, schedule["project_id"]),
        )


def _claim(db_path: Path, now: float) -> dict | None:
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _enqueue_due_schedules(conn, now)
        conn.execute(
            """
            UPDATE story_analysis_jobs SET status = 'failed', error_code = 'lease_expired',
                lease_token = NULL, lease_expires_at = NULL, finished_at = ?
            WHERE status = 'running' AND lease_expires_at <= ? AND attempts >= ?
            """,
            (now, now, MAX_ATTEMPTS),
        )
        candidate = conn.execute(
            """
            SELECT job_id, project_id FROM story_analysis_jobs
            WHERE (status = 'queued' AND available_at <= ?)
                OR (status = 'running' AND lease_expires_at <= ?)
            ORDER BY created_at, job_id LIMIT 1
            """,
            (now, now),
        ).fetchone()
        if candidate is None:
            return None
        conn.execute(
            """
            UPDATE story_analysis_jobs SET status = 'running', attempts = attempts + 1,
                lease_token = ?, lease_expires_at = ?, error_code = NULL
            WHERE job_id = ?
            """,
            (uuid4().hex, now + LEASE_SECONDS, candidate["job_id"]),
        )
        return dict(_job(conn, candidate["project_id"], candidate["job_id"]))


def _finish(conn: sqlite3.Connection, job: dict, status: str, *, run_id=None, error=None) -> bool:
    now = time()
    if status == "succeeded" and _manifest(conn, job["project_id"]) != job["manifest_sha256"]:
        raise StoryConflict("The source changed before analysis committed.")
    retry = status == "failed" and job["attempts"] < MAX_ATTEMPTS
    updated = conn.execute(
        """
        UPDATE story_analysis_jobs SET status = ?, analysis_run_id = ?, error_code = ?,
            available_at = ?, finished_at = ?, lease_token = NULL, lease_expires_at = NULL
        WHERE job_id = ? AND status = 'running' AND lease_token = ? AND lease_expires_at > ?
        """,
        (
            "queued" if retry else status, run_id, error,
            now + 5 * 2 ** (job["attempts"] - 1) if retry else now,
            None if retry else now, job["job_id"], job["lease_token"], now,
        ),
    )
    if updated.rowcount == 1 and not retry and status in {"succeeded", "failed"}:
        from story.telegram import enqueue_project_update

        kind = "analysis_ready" if status == "succeeded" else "analysis_failed"
        enqueue_project_update(conn, job["project_id"], kind, job["job_id"])
    return updated.rowcount == 1


def work_one(db_path: Path) -> dict | None:
    """Recover or process one due job. Source analysis and completion commit together."""
    init_db(db_path)
    job = _claim(db_path, time())
    if job is None:
        return None
    project_id = job["project_id"]
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if _manifest(conn, project_id) != job["manifest_sha256"]:
            _finish(conn, job, "superseded", error="source_changed")
            return _public(_job(conn, project_id, job["job_id"]))

    def before_commit(conn: sqlite3.Connection, run_id: str) -> None:
        if not _finish(conn, job, "succeeded", run_id=run_id):
            raise StoryConflict("The analysis worker lost its lease before commit.")

    result = run_project_analysis(
        db_path, project_id, gap_threshold_seconds=job["gap_threshold_seconds"], before_commit=before_commit,
    )
    if result.status != "SUCCESS":
        with db_session(db_path) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if _manifest(conn, project_id) != job["manifest_sha256"]:
                _finish(conn, job, "superseded", error="source_changed")
            elif result.status == "SKIPPED_UNCHANGED":
                _finish(conn, job, "succeeded", run_id=result.run_id)
            else:
                _finish(conn, job, "failed", error="analysis_failed")
    return inspect_job(db_path, project_id, job["job_id"])

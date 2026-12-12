"""SQLite database connection and versioned schema management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from story.postgres import PostgresConnection, PostgresDatabase

SCHEMA_VERSION = 14
Database = Path | PostgresDatabase

CONTENT_DRAFTS_SQL = """
CREATE TABLE IF NOT EXISTS content_drafts (
    draft_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    candidate_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    storytelling_mode TEXT NOT NULL DEFAULT 'retrospective',
    current_version_number INTEGER NOT NULL DEFAULT 1,
    current_version_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending_review',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    project_name TEXT NOT NULL,
    latest_manifest_hash TEXT,
    latest_import_status TEXT NOT NULL,
    latest_imported_at TEXT,
    latest_exported_at TEXT,
    storytelling_mode TEXT NOT NULL DEFAULT 'retrospective',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    extra_fields_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS import_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    source_path TEXT NOT NULL,
    manifest_version TEXT,
    schema_version TEXT,
    exporter_version TEXT,
    manifest_sha256 TEXT,
    exported_at TEXT,
    imported_at TEXT NOT NULL,
    status TEXT NOT NULL,
    error_report_json TEXT,
    conversation_count INTEGER NOT NULL DEFAULT 0,
    parent_count INTEGER NOT NULL DEFAULT 0,
    subagent_count INTEGER NOT NULL DEFAULT 0,
    event_count INTEGER NOT NULL DEFAULT 0,
    artifact_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    parent_conversation_id TEXT,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    last_modified_time TEXT,
    status TEXT NOT NULL,
    source_transcript TEXT,
    is_truncated_source INTEGER NOT NULL DEFAULT 0,
    source_transcript_sha256 TEXT,
    source_metadata_sha256 TEXT,
    source_checksums_sha256 TEXT,
    export_file TEXT NOT NULL,
    export_file_sha256 TEXT NOT NULL,
    export_file_size_bytes INTEGER,
    event_count INTEGER NOT NULL DEFAULT 0,
    corrupted_line_count INTEGER NOT NULL DEFAULT 0,
    schema_version TEXT,
    exporter_version TEXT,
    extra_fields_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS conversation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    parent_conversation_id TEXT,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    sequence_number INTEGER NOT NULL,
    source_line_number INTEGER,
    step_index INTEGER,
    timestamp TEXT,
    timestamp_source TEXT,
    source TEXT,
    original_type TEXT NOT NULL,
    role TEXT NOT NULL,
    content_type TEXT NOT NULL,
    classification_confidence TEXT,
    content_json TEXT NOT NULL DEFAULT 'null',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    tool_name TEXT,
    has_thinking INTEGER NOT NULL DEFAULT 0,
    extra_metadata_json TEXT NOT NULL DEFAULT '{}',
    source_reference TEXT NOT NULL,
    source_line_sha256 TEXT,
    content_hash TEXT,
    attachment_references_json TEXT NOT NULL DEFAULT '[]',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    extra_fields_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS session_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER,
    extra_fields_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_import_runs_project_id ON import_runs(project_id);
CREATE INDEX IF NOT EXISTS idx_conversations_project_id ON conversations(project_id);
CREATE INDEX IF NOT EXISTS idx_conversations_parent_id ON conversations(parent_conversation_id);
CREATE INDEX IF NOT EXISTS idx_events_project_id ON conversation_events(project_id);
CREATE INDEX IF NOT EXISTS idx_events_conversation_id ON conversation_events(conversation_id);
CREATE INDEX IF NOT EXISTS idx_events_parent_id ON conversation_events(parent_conversation_id);
CREATE INDEX IF NOT EXISTS idx_events_conv_seq ON conversation_events(conversation_id, sequence_number);
CREATE INDEX IF NOT EXISTS idx_events_original_type ON conversation_events(original_type);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON conversation_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_artifacts_project_id ON session_artifacts(project_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_conversation_id ON session_artifacts(conversation_id);

CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    algorithm_version TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    gap_threshold_seconds INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    status TEXT NOT NULL,
    event_count INTEGER NOT NULL DEFAULT 0,
    work_event_count INTEGER NOT NULL DEFAULT 0,
    episode_count INTEGER NOT NULL DEFAULT 0,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    ambiguous_count INTEGER NOT NULL DEFAULT 0,
    unresolved_count INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS work_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    work_event_id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    parent_conversation_id TEXT,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    source_event_id TEXT NOT NULL REFERENCES conversation_events(event_id) ON DELETE CASCADE,
    sequence_number INTEGER NOT NULL,
    timestamp TEXT,
    timestamp_source TEXT,
    timestamp_known INTEGER NOT NULL DEFAULT 1,
    original_type TEXT NOT NULL,
    original_role TEXT NOT NULL,
    original_content_type TEXT NOT NULL,
    original_confidence TEXT,
    category TEXT NOT NULL,
    inferred_subtype TEXT,
    classification_confidence TEXT NOT NULL,
    classification_reason TEXT NOT NULL,
    evidence_type TEXT NOT NULL,
    is_ambiguous INTEGER NOT NULL DEFAULT 0,
    is_claim_only INTEGER NOT NULL DEFAULT 0,
    episode_id TEXT,
    analysis_version TEXT NOT NULL,
    run_id TEXT NOT NULL,
    UNIQUE(project_id, source_event_id)
);

CREATE TABLE IF NOT EXISTS development_episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    parent_conversation_id TEXT,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    episode_type TEXT NOT NULL,
    title TEXT NOT NULL,
    start_timestamp TEXT,
    end_timestamp TEXT,
    timestamp_known INTEGER NOT NULL DEFAULT 1,
    first_sequence_number INTEGER NOT NULL,
    last_sequence_number INTEGER NOT NULL,
    event_count INTEGER NOT NULL DEFAULT 0,
    source_event_ids_json TEXT NOT NULL DEFAULT '[]',
    segmentation_reason TEXT NOT NULL,
    classification_confidence TEXT NOT NULL,
    category_counts_json TEXT NOT NULL DEFAULT '{}',
    analysis_version TEXT NOT NULL,
    run_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS story_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    candidate_type TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    start_timestamp TEXT,
    end_timestamp TEXT,
    conversation_ids_json TEXT NOT NULL DEFAULT '[]',
    episode_ids_json TEXT NOT NULL DEFAULT '[]',
    claim_status TEXT NOT NULL,
    confidence TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending_review',
    unresolved_questions_json TEXT NOT NULL DEFAULT '[]',
    analysis_version TEXT NOT NULL,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS story_candidate_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL REFERENCES story_candidates(candidate_id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    source_event_id TEXT REFERENCES conversation_events(event_id) ON DELETE CASCADE,
    work_event_id TEXT REFERENCES work_events(work_event_id) ON DELETE CASCADE,
    episode_id TEXT REFERENCES development_episodes(episode_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL,
    evidence_type TEXT NOT NULL,
    claim_text TEXT NOT NULL,
    support_role TEXT NOT NULL,
    source_reference TEXT NOT NULL,
    is_verified INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_project_id ON analysis_runs(project_id);
CREATE INDEX IF NOT EXISTS idx_work_events_project_id ON work_events(project_id);
CREATE INDEX IF NOT EXISTS idx_work_events_conversation_id ON work_events(conversation_id);
CREATE INDEX IF NOT EXISTS idx_work_events_episode_id ON work_events(episode_id);
CREATE INDEX IF NOT EXISTS idx_work_events_category ON work_events(category);
CREATE INDEX IF NOT EXISTS idx_work_events_source_event_id ON work_events(source_event_id);
CREATE INDEX IF NOT EXISTS idx_episodes_project_id ON development_episodes(project_id);
CREATE INDEX IF NOT EXISTS idx_episodes_conversation_id ON development_episodes(conversation_id);
CREATE INDEX IF NOT EXISTS idx_episodes_start_ts ON development_episodes(start_timestamp);
CREATE INDEX IF NOT EXISTS idx_candidates_project_id ON story_candidates(project_id);
CREATE INDEX IF NOT EXISTS idx_candidates_type ON story_candidates(candidate_type);
CREATE INDEX IF NOT EXISTS idx_candidate_evidence_candidate_id ON story_candidate_evidence(candidate_id);
CREATE INDEX IF NOT EXISTS idx_candidate_evidence_source_event_id ON story_candidate_evidence(source_event_id);

""" + CONTENT_DRAFTS_SQL + """
CREATE TABLE IF NOT EXISTS draft_versions (
    version_id TEXT PRIMARY KEY,
    draft_id TEXT NOT NULL REFERENCES content_drafts(draft_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    title_or_hook TEXT NOT NULL DEFAULT '',
    body_text TEXT NOT NULL,
    platform TEXT NOT NULL,
    platform_metadata_json TEXT NOT NULL DEFAULT '{}',
    evidence_snapshot_json TEXT NOT NULL DEFAULT '{}',
    factual_claims_json TEXT NOT NULL DEFAULT '[]',
    claim_validation_json TEXT NOT NULL DEFAULT '{}',
    platform_validation_json TEXT NOT NULL DEFAULT '{}',
    style_instructions TEXT NOT NULL DEFAULT '',
    model_provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(draft_id, version_number)
);

CREATE TABLE IF NOT EXISTS draft_reviews (
    review_id TEXT PRIMARY KEY,
    draft_id TEXT NOT NULL REFERENCES content_drafts(draft_id) ON DELETE CASCADE,
    version_id TEXT NOT NULL REFERENCES draft_versions(version_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    reviewed_content_hash TEXT NOT NULL,
    decision TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT PRIMARY KEY,
    draft_id TEXT REFERENCES content_drafts(draft_id) ON DELETE SET NULL,
    version_id TEXT REFERENCES draft_versions(version_id) ON DELETE SET NULL,
    project_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    is_external INTEGER NOT NULL DEFAULT 0,
    consent_granted INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    usage_metadata_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_content_drafts_project_id ON content_drafts(project_id);
CREATE INDEX IF NOT EXISTS idx_content_drafts_candidate_id ON content_drafts(candidate_id);
CREATE INDEX IF NOT EXISTS idx_draft_versions_draft_id ON draft_versions(draft_id, version_number);
CREATE INDEX IF NOT EXISTS idx_draft_reviews_draft_id ON draft_reviews(draft_id, version_id);
CREATE INDEX IF NOT EXISTS idx_model_runs_project_id ON model_runs(project_id, candidate_id);

CREATE TABLE IF NOT EXISTS archived_conversations (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL,
    superseded_by_manifest_hash TEXT NOT NULL,
    archived_at TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    PRIMARY KEY (project_id, conversation_id, superseded_by_manifest_hash, archived_at)
);

CREATE TABLE IF NOT EXISTS story_series (
    series_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_story_series_project ON story_series(project_id);

CREATE TABLE IF NOT EXISTS story_outlines (
    outline_id TEXT PRIMARY KEY,
    series_id TEXT NOT NULL REFERENCES story_series(series_id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    outline_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (series_id, version)
);

CREATE TABLE IF NOT EXISTS story_revisions (
    revision_id TEXT PRIMARY KEY,
    outline_id TEXT NOT NULL REFERENCES story_outlines(outline_id) ON DELETE CASCADE,
    series_id TEXT NOT NULL REFERENCES story_series(series_id) ON DELETE CASCADE,
    episode_key TEXT NOT NULL,
    platform TEXT NOT NULL CHECK (platform IN ('canonical', 'x', 'reddit', 'discord')),
    prior_revision_id TEXT REFERENCES story_revisions(revision_id),
    input_revision_id TEXT REFERENCES story_revisions(revision_id),
    request_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (series_id, request_key)
);
CREATE INDEX IF NOT EXISTS idx_story_revisions_stream
    ON story_revisions(series_id, episode_key, platform);

CREATE TABLE IF NOT EXISTS story_revision_reviews (
    revision_id TEXT PRIMARY KEY REFERENCES story_revisions(revision_id) ON DELETE CASCADE,
    actor TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected', 'changes_requested')),
    content_hash TEXT NOT NULL,
    notes TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS story_generation_runs (
    series_id TEXT NOT NULL REFERENCES story_series(series_id) ON DELETE CASCADE,
    request_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    revision_id TEXT REFERENCES story_revisions(revision_id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    PRIMARY KEY (series_id, request_key)
);

CREATE TABLE IF NOT EXISTS story_generation_attempts (
    series_id TEXT NOT NULL,
    request_key TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    outcome TEXT NOT NULL,
    duration_ms INTEGER,
    FOREIGN KEY (series_id, request_key) REFERENCES story_generation_runs(series_id, request_key) ON DELETE CASCADE,
    PRIMARY KEY (series_id, request_key, attempt_number)
);

CREATE TABLE IF NOT EXISTS story_hosted_consent (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    grant_id TEXT NOT NULL,
    destinations TEXT NOT NULL,
    granted INTEGER NOT NULL CHECK (granted IN (0, 1)),
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS story_hosted_jobs (
    series_id TEXT NOT NULL,
    request_key TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    episode_key TEXT NOT NULL,
    platform TEXT NOT NULL,
    request_json TEXT NOT NULL,
    grant_id TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    due_at REAL,
    cycles INTEGER NOT NULL DEFAULT 0,
    lease_id TEXT,
    lease_until REAL,
    PRIMARY KEY (series_id, request_key),
    FOREIGN KEY (series_id, request_key) REFERENCES story_generation_runs(series_id, request_key) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ix_story_hosted_due ON story_hosted_jobs(project_id, state, due_at);

CREATE TABLE IF NOT EXISTS story_hosted_reservations (
    reservation_id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    reserved_at REAL NOT NULL,
    reserved_tokens INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_story_hosted_capacity ON story_hosted_reservations(provider, reserved_at);

CREATE TABLE IF NOT EXISTS story_hosted_route_state (
    provider TEXT NOT NULL,
    credential_fingerprint TEXT NOT NULL,
    reason TEXT NOT NULL,
    retry_at REAL,
    PRIMARY KEY (provider, credential_fingerprint)
);

CREATE TABLE IF NOT EXISTS story_publication_receipts (
    receipt_id TEXT PRIMARY KEY,
    revision_id TEXT NOT NULL REFERENCES story_revisions(revision_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    destination TEXT NOT NULL,
    public_url TEXT,
    published_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    recorded_by TEXT NOT NULL,
    UNIQUE (revision_id, destination, published_at)
);

CREATE TABLE IF NOT EXISTS story_analysis_jobs (
    job_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    request_key TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    gap_threshold_seconds INTEGER NOT NULL CHECK (gap_threshold_seconds > 0),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'superseded')),
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at REAL NOT NULL,
    lease_token TEXT,
    lease_expires_at REAL,
    analysis_run_id TEXT,
    error_code TEXT,
    created_at REAL NOT NULL,
    finished_at REAL,
    UNIQUE (project_id, request_key)
);
CREATE INDEX IF NOT EXISTS idx_story_analysis_jobs_claim
    ON story_analysis_jobs(status, available_at, created_at);

CREATE TABLE IF NOT EXISTS story_analysis_schedules (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    interval_seconds INTEGER NOT NULL CHECK (interval_seconds BETWEEN 60 AND 604800),
    gap_threshold_seconds INTEGER NOT NULL CHECK (gap_threshold_seconds > 0),
    next_due_at REAL,
    last_tick_at REAL
);

CREATE TABLE IF NOT EXISTS story_owner_sessions (
    token_hash TEXT PRIMARY KEY,
    credential_id TEXT NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS story_sign_in_attempts (
    slot INTEGER PRIMARY KEY,
    attempts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS story_telegram_pairing (
    digest TEXT PRIMARY KEY,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS story_telegram_link (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    link_id TEXT NOT NULL,
    user_id BIGINT NOT NULL,
    chat_id BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS story_telegram_consent (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    link_id TEXT NOT NULL,
    grant_id TEXT NOT NULL,
    preview INTEGER NOT NULL CHECK (preview IN (0, 1))
);

CREATE TABLE IF NOT EXISTS story_telegram_updates (
    update_id BIGINT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS story_telegram_outbox (
    notification_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    series_id TEXT NOT NULL REFERENCES story_series(series_id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL UNIQUE REFERENCES story_revisions(revision_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    grant_id TEXT NOT NULL,
    state TEXT NOT NULL,
    due_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    message_id BIGINT
);
CREATE INDEX IF NOT EXISTS ix_story_telegram_due ON story_telegram_outbox(state, due_at);

CREATE TABLE IF NOT EXISTS story_telegram_project_events (
    event_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    grant_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    due_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_story_telegram_event_due ON story_telegram_project_events(state, due_at);
"""


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl_type: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


def get_connection(db_path: Database) -> sqlite3.Connection | PostgresConnection:
    """Open a repository connection with named rows."""
    if isinstance(db_path, PostgresDatabase):
        return db_path.connect()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: Database) -> None:
    """Initialize the database schema and apply versioned migrations."""
    if isinstance(db_path, PostgresDatabase):
        db_path.initialize(SCHEMA_SQL, SCHEMA_VERSION)
        return
    conn = get_connection(db_path)
    try:
        with conn:
            conn.executescript(SCHEMA_SQL)
            # Additive v1 -> v2 migration for existing databases
            _ensure_column(
                conn,
                "projects",
                "storytelling_mode",
                "TEXT NOT NULL DEFAULT 'retrospective'",
            )
            now = datetime.now(timezone.utc).isoformat()
            for ver in (1, 2, 3):
                row = conn.execute(
                    "SELECT version FROM schema_migrations WHERE version = ?",
                    (ver,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (ver, now),
                    )
        if conn.execute("SELECT 1 FROM schema_migrations WHERE version = 4").fetchone() is None:
            _migrate_v4(conn, now)
        for version in range(5, SCHEMA_VERSION + 1):
            if conn.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (version,)).fetchone() is None:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, now),
                    )
    finally:
        conn.close()


def _migrate_v4(conn: sqlite3.Connection, applied_at: str) -> None:
    """Keep draft identity independent of replaceable analysis candidates."""
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM schema_migrations WHERE version = 4").fetchone():
                return
            foreign_keys = conn.execute("PRAGMA foreign_key_list(content_drafts)").fetchall()
            if any(key["table"] == "story_candidates" for key in foreign_keys):
                conn.execute(CONTENT_DRAFTS_SQL.replace("content_drafts", "content_drafts_v4", 1))
                columns = (
                    "draft_id, project_id, candidate_id, platform, storytelling_mode, "
                    "current_version_number, current_version_id, status, created_at, updated_at"
                )
                conn.execute(
                    f"INSERT INTO content_drafts_v4 ({columns}) SELECT {columns} FROM content_drafts"
                )
                conn.execute("DROP TABLE content_drafts")
                conn.execute("ALTER TABLE content_drafts_v4 RENAME TO content_drafts")
                conn.execute("CREATE INDEX idx_content_drafts_project_id ON content_drafts(project_id)")
                conn.execute("CREATE INDEX idx_content_drafts_candidate_id ON content_drafts(candidate_id)")
                if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise sqlite3.IntegrityError("Draft migration produced a foreign key violation.")
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (4, ?)", (applied_at,)
            )
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


@contextmanager
def db_session(db_path: Database) -> Iterator[sqlite3.Connection | PostgresConnection]:
    """Yield a repository connection and close it cleanly."""
    conn = get_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()

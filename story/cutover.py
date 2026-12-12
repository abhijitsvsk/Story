"""Copy a point-in-time local Story snapshot to an empty PostgreSQL workspace."""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from story.db import PostgresDatabase, SCHEMA_SQL, db_session, init_db


_TABLES = re.findall(r"^CREATE TABLE IF NOT EXISTS (\w+) \(", SCHEMA_SQL, flags=re.MULTILINE)
_EXCLUDED = {
    "schema_migrations", "story_owner_sessions", "story_sign_in_attempts", "story_hosted_consent",
    "story_hosted_jobs", "story_hosted_reservations", "story_hosted_route_state", "story_analysis_schedules",
}


def copy_sqlite_story(source: Path, target: PostgresDatabase) -> dict[str, int]:
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Choose a local Story database file.")
    with TemporaryDirectory(prefix="story-cutover-") as directory:
        snapshot = Path(directory) / "snapshot.sqlite"
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as old:
            required = old.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'")
            if required.fetchone() is None:
                raise ValueError("The source file is not a Story database.")
            with closing(sqlite3.connect(snapshot)) as backup:
                old.backup(backup)
        init_db(snapshot)
        init_db(target)
        return _copy_snapshot(snapshot, target)


def _copy_snapshot(snapshot: Path, target: PostgresDatabase) -> dict[str, int]:
    tables = [table for table in _TABLES if table not in _EXCLUDED and not table.startswith("story_telegram_")]
    report: dict[str, int] = {}
    with db_session(snapshot) as source, db_session(target) as destination, destination:
        destination.execute("BEGIN IMMEDIATE")
        if any(destination.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in tables):
            raise ValueError("The target Story workspace must be empty before a cutover copy.")
        for table in tables:
            result = destination.execute(f"SELECT * FROM {table} LIMIT 0")
            columns = [column.name for column in result.description if column.name != "revision_sequence"]
            if any(not re.fullmatch(r"[a-z][a-z0-9_]*", column) for column in columns):
                raise ValueError("Unexpected database column in the target workspace.")
            fields = ", ".join(columns)
            placeholders = ", ".join("?" for _ in columns)
            rows = source.execute(f"SELECT {fields} FROM {table} ORDER BY rowid")
            copied = 0
            while batch := rows.fetchmany(500):
                destination.executemany(f"INSERT INTO {table} ({fields}) VALUES ({placeholders})",
                                        [tuple(row) for row in batch])
                copied += len(batch)
            count = destination.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if count != copied:
                raise ValueError(f"The copy count differs for {table}.")
            report[table] = count
            if "id" in columns and copied:
                sequence = destination.execute("SELECT pg_get_serial_sequence(?, 'id')", (table,)).fetchone()[0]
                if sequence:
                    maximum = destination.execute(f"SELECT MAX(id) FROM {table}").fetchone()[0]
                    destination.execute("SELECT setval(?::regclass, ?)", (sequence, maximum))
        now = datetime.now(timezone.utc)
        destination.execute("UPDATE story_generation_runs SET status = 'failed', finished_at = ? WHERE status = 'running'",
                            (now.isoformat(),))
        destination.execute("""
            UPDATE story_analysis_jobs SET status = 'cancelled', finished_at = ?, lease_token = NULL,
              lease_expires_at = NULL, error_code = 'workspace_cutover'
            WHERE status IN ('queued', 'running')
            """, (now.timestamp(),))
    return report

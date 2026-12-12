"""Tests for local SQLite schema integrity, versioning, and indexes."""

from __future__ import annotations

from pathlib import Path

from story.db import SCHEMA_VERSION, db_session, init_db
from story.importer import import_pka_export
from tests.conftest import build_pka_export


def test_schema_version_and_required_indexes(tmp_db: Path) -> None:
    init_db(tmp_db)
    with db_session(tmp_db) as conn:
        ver = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()["v"]
        assert ver == SCHEMA_VERSION

        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1

        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        expected = {
            "idx_conversations_project_id",
            "idx_conversations_parent_id",
            "idx_events_project_id",
            "idx_events_conversation_id",
            "idx_events_parent_id",
            "idx_events_conv_seq",
            "idx_events_original_type",
            "idx_events_timestamp",
        }
        assert expected.issubset(indexes)


def test_database_is_rebuildable_from_pka_export(tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path / "export")
    db1 = tmp_path / "db1.db"
    db2 = tmp_path / "db2.db"

    r1 = import_pka_export(db1, export_dir)
    r2 = import_pka_export(db2, export_dir)

    assert r1.status == "SUCCESS"
    assert r2.status == "SUCCESS"
    assert r1.event_count == r2.event_count
    assert r1.conversation_count == r2.conversation_count
    assert r1.artifact_count == r2.artifact_count

import os
from uuid import uuid4

import pytest


@pytest.fixture
def postgres_db():
    dsn = os.environ.get("STORY_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set STORY_TEST_POSTGRES_DSN to a disposable local PostgreSQL instance.")
    import psycopg2
    from psycopg2 import sql
    from psycopg2.extensions import parse_dsn
    from story.db import PostgresDatabase

    assert parse_dsn(dsn).get("host") in ("127.0.0.1", "localhost"), "PostgreSQL tests require a loopback server."
    schema = f"story_test_{uuid4().hex}"
    try:
        yield PostgresDatabase(dsn, schema=schema, require_tls=False)
    finally:
        with psycopg2.connect(dsn) as connection, connection.cursor() as cursor:
            cursor.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def test_postgres_runs_the_story_import_analysis_and_review_flow(postgres_db, tmp_path):
    from story import canonical
    from story.analysis_jobs import enqueue_analysis, work_one
    from story.importer import import_pka_export
    from story.outline_suggestions import suggest_outline
    from tests.conftest import build_pka_export

    export = build_pka_export(tmp_path)
    imported = import_pka_export(postgres_db, export)
    assert imported.status == "SUCCESS"
    assert import_pka_export(postgres_db, export).status == "SKIPPED_UNCHANGED"
    enqueue_analysis(postgres_db, "demo-proj", "first-tick", imported.manifest_sha256)
    assert work_one(postgres_db)["status"] == "succeeded"
    outline = canonical.OutlineInput(**suggest_outline(postgres_db, "demo-proj"))
    series = canonical.save_outline(postgres_db, "demo-proj", outline)
    content = canonical.RevisionInput(
        outline_id=series["outline_id"], request_key="opening", title="Project start",
        expected_revision_id=None, input_revision_id=None,
        body="The project started with a request to build a feature.",
        claims=[canonical.ClaimInput(text="The author requested a feature.", evidence_ids=outline.episodes[0].evidence_ids)],
    )
    episode = canonical.save_revision(postgres_db, "demo-proj", series["series_id"], outline.episodes[0].key, "canonical", content)
    approval = canonical.ReviewInput(decision="approved", expected_content_hash=episode["content_hash"])
    approved = canonical.review_revision(postgres_db, "demo-proj", series["series_id"], episode["revision_id"], approval, actor="test")
    assert approved["status"] == "approved"


def test_copy_sqlite_preserves_the_exact_approved_revision(postgres_db, tmp_db, tmp_path):
    from story import canonical
    from story.cutover import copy_sqlite_story
    from tests.test_canonical import _outline, _revision

    outline = _outline(tmp_db, tmp_path)
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**outline))
    episode = canonical.save_revision(
        tmp_db, "demo-proj", series["series_id"], "intro", "canonical",
        canonical.RevisionInput(**_revision(series, "source-revision", event_id="parent-1:L1")),
    )
    approved = canonical.review_revision(
        tmp_db, "demo-proj", series["series_id"], episode["revision_id"],
        canonical.ReviewInput(decision="approved", expected_content_hash=episode["content_hash"]), actor="source-owner",
    )
    original = canonical.get_series(tmp_db, "demo-proj", series["series_id"])
    counts = copy_sqlite_story(tmp_db, postgres_db)
    assert counts["story_revision_reviews"] == 1
    other = canonical.get_series(postgres_db, "demo-proj", series["series_id"])
    assert other["outline"] == original["outline"]
    assert other["revisions"] == [approved]
    with pytest.raises(ValueError, match="must be empty"):
        copy_sqlite_story(tmp_db, postgres_db)


def test_hosted_postgres_owner_worker_and_telegram_share_the_same_review(postgres_db, tmp_path):
    from fastapi.testclient import TestClient
    from story import canonical
    from story.access import OwnerAccess, hash_password
    from story.api import create_app
    from tests.test_canonical import _outline, _revision
    from tests.test_telegram_review import ORIGIN, SECRET, USER, RecordingBot

    outline = _outline(postgres_db, tmp_path)
    series = canonical.save_outline(postgres_db, "demo-proj", canonical.OutlineInput(**outline))
    passphrase = "postgres owner fixture passphrase"
    worker = "test-postgres-worker-token-at-least-32-bytes"
    bot = RecordingBot()
    app = create_app(postgres_db, access=OwnerAccess(ORIGIN, hash_password(passphrase)), worker_token=worker, telegram=bot)
    browser = TestClient(app, base_url=ORIGIN)
    assert browser.post("/sign-in", data={"password": passphrase}, headers={"Origin": ORIGIN}).status_code == 200
    code = browser.post("/api/telegram/pair", headers={"Origin": ORIGIN}).json()["code"]
    telegram = {"X-Telegram-Bot-Api-Secret-Token": SECRET}
    pair = {"from": {"id": USER}, "chat": {"id": USER, "type": "private"}, "text": f"/start {code}"}
    assert browser.post("/telegram/webhook", json={"update_id": 1, "message": pair}, headers=telegram).status_code == 200
    grant = browser.put("/api/projects/demo-proj/telegram-consent", json={"preview": True}, headers={"Origin": ORIGIN})
    assert grant.status_code == 200
    episode = canonical.save_revision(
        postgres_db, "demo-proj", series["series_id"], "intro", "canonical",
        canonical.RevisionInput(**_revision(series, "shared-review", event_id="parent-1:L1")),
    )
    machine = TestClient(app, base_url=ORIGIN)
    assert machine.post("/internal/jobs/tick", headers={"Authorization": f"Bearer {worker}"}).json()["telegram"] == "sent"
    button = next(button for row in bot.sent[0][2] for button in row if button["text"] == "Approve draft")
    callback = {"id": "fake-callback", "data": button["callback_data"], "from": {"id": USER}, "message": pair}
    answer = machine.post("/telegram/webhook", json={"update_id": 2, "callback_query": callback}, headers=telegram)
    assert answer.json()["text"] == "Draft approved."
    revision = browser.get(f"/api/projects/demo-proj/series/{series['series_id']}/revisions/{episode['revision_id']}").json()
    assert revision["status"] == "approved" and revision["actor"] == "owner:telegram"

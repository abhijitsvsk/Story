"""Acceptance tests for source-pinned local worker jobs."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from story import analysis_jobs
from story import __main__ as cli
from story.db import db_session
from story.importer import import_pka_export
from tests.conftest import build_pka_export


def test_background_analysis_is_project_scoped_and_idempotent(client, tmp_db, tmp_path):
    source = import_pka_export(tmp_db, build_pka_export(tmp_path))
    path = "/api/projects/demo-proj/analysis-jobs"
    payload = {"request_key": "import-check", "manifest_sha256": source.manifest_sha256}
    response = client.post(path, json=payload)
    assert response.status_code == 202
    queued = response.json()
    assert queued["status"] == "queued"
    assert "lease_token" not in queued
    assert client.post(path, json=payload).json()["job_id"] == queued["job_id"]
    assert client.post(path, json={**payload, "gap_threshold_seconds": 60}).status_code == 409
    assert client.get(f"/api/projects/other/analysis-jobs/{queued['job_id']}").status_code == 404
    complete = analysis_jobs.work_one(tmp_db)
    assert complete["status"] == "succeeded"
    assert complete["analysis_run_id"]
    assert client.get(f"{path}/{queued['job_id']}").json() == complete
    assert analysis_jobs.work_one(tmp_db) is None


def test_worker_can_reclaim_expired_job_and_fence_late_completion(tmp_db, tmp_path, monkeypatch):
    manifest = import_pka_export(tmp_db, build_pka_export(tmp_path)).manifest_sha256
    monkeypatch.setattr(analysis_jobs, "time", lambda: 1000.0)
    queued = analysis_jobs.enqueue_analysis(tmp_db, "demo-proj", "interrupted", manifest)
    simultaneous = Barrier(2)

    def claim():
        simultaneous.wait(timeout=5)
        return analysis_jobs._claim(tmp_db, 1000.0)

    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = [future.result() for future in [workers.submit(claim), workers.submit(claim)]]
    active = [job for job in claims if job]
    assert len(active) == 1 and active[0]["job_id"] == queued["job_id"]
    monkeypatch.setattr(analysis_jobs, "time", lambda: 1400.0)
    replacement = analysis_jobs._claim(tmp_db, 1400.0)
    assert replacement["attempts"] == 2
    with db_session(tmp_db) as conn, conn:
        assert not analysis_jobs._finish(conn, active[0], "succeeded", run_id="late")
        assert analysis_jobs._finish(conn, replacement, "succeeded", run_id="recovered")
    assert analysis_jobs.inspect_job(tmp_db, "demo-proj", queued["job_id"])["analysis_run_id"] == "recovered"


def test_queued_cancellation_and_changed_source_do_not_run_analysis(tmp_db, tmp_path):
    export = build_pka_export(tmp_path)
    source = import_pka_export(tmp_db, export)
    cancelled = analysis_jobs.enqueue_analysis(tmp_db, "demo-proj", "cancel", source.manifest_sha256)
    assert analysis_jobs.cancel_job(tmp_db, "demo-proj", cancelled["job_id"])["status"] == "cancelled"
    changed = analysis_jobs.enqueue_analysis(tmp_db, "demo-proj", "old-source", source.manifest_sha256)
    manifest_path = export / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["project_name"] = "Renamed project"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert import_pka_export(tmp_db, export).status == "SUCCESS"
    job = analysis_jobs.work_one(tmp_db)
    assert job["job_id"] == changed["job_id"]
    assert job["status"] == "superseded"
    with db_session(tmp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM analysis_runs").fetchone()[0] == 0


def test_schedule_queues_each_accepted_import_once_and_can_be_disabled(client, tmp_db, tmp_path, monkeypatch):
    export = build_pka_export(tmp_path)
    assert import_pka_export(tmp_db, export).status == "SUCCESS"
    clock = [1000.0]
    monkeypatch.setattr(analysis_jobs, "time", lambda: clock[0])
    path = "/api/projects/demo-proj/analysis-schedule"
    assert client.get(path).json() == {"schedule": None}
    settings = {"enabled": True, "interval_seconds": 60}
    response = client.put(path, json=settings)
    assert response.status_code == 200
    assert response.json()["schedule"]["next_due_at"] == 1000.0
    first = analysis_jobs.work_one(tmp_db)
    assert first["status"] == "succeeded"
    assert client.put(path, json=settings).json()["schedule"]["next_due_at"] == 1060.0

    clock[0] = 1060.0
    assert analysis_jobs.work_one(tmp_db) is None
    assert client.get(path).json()["schedule"]["last_tick_at"] == 1060.0

    manifest = export / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["project_name"] = "Newly accepted snapshot"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    changed = import_pka_export(tmp_db, export)
    assert changed.status == "SUCCESS"
    clock[0] = 1120.0
    second = analysis_jobs.work_one(tmp_db)
    assert second["status"] == "succeeded" and second["job_id"] != first["job_id"]
    assert second["manifest_sha256"] == changed.manifest_sha256
    assert client.put(path, json={**settings, "enabled": False}).json()["schedule"]["next_due_at"] is None
    clock[0] = 3000.0
    assert analysis_jobs.work_one(tmp_db) is None


def test_simultaneous_ticks_enqueue_one_scheduled_job(tmp_db, tmp_path, monkeypatch):
    assert import_pka_export(tmp_db, build_pka_export(tmp_path)).status == "SUCCESS"
    monkeypatch.setattr(analysis_jobs, "time", lambda: 1000.0)
    analysis_jobs.set_schedule(tmp_db, "demo-proj", enabled=True, interval_seconds=60)
    simultaneous = Barrier(2)

    def claim():
        simultaneous.wait(timeout=5)
        return analysis_jobs._claim(tmp_db, 1000.0)

    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = list(workers.map(lambda _: claim(), range(2)))
    assert sum(job is not None for job in claims) == 1
    with db_session(tmp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM story_analysis_jobs").fetchone()[0] == 1


def test_worker_watch_processes_due_jobs_then_waits(tmp_db, monkeypatch, capsys):
    jobs = iter([{"job_id": "completed", "status": "succeeded"}, None])
    monkeypatch.setattr(analysis_jobs, "work_one", lambda db_path: next(jobs))

    def stop(delay):
        assert delay == 5
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "sleep", stop)
    assert cli.main(["work", "--watch", "--db", str(tmp_db)]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == "completed"

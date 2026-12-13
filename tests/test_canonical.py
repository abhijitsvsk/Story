"""Acceptance checks for the local, provider-free story workflow."""

import json
from io import BytesIO
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from story import canonical, generation
from story.ai_provider import ProviderRateLimitError, SyntheticMockAdapter
from story.api import create_app
from story.importer import import_pka_export
from story.validators import count_x_weighted_chars, normalize_model_thread_flag, uncovered_details, validate_generated_platform
from tests.conftest import build_pka_export


def _outline(tmp_db: Path, tmp_path: Path) -> dict:
    imported = import_pka_export(tmp_db, build_pka_export(tmp_path))
    assert imported.status == "SUCCESS"
    return {
        "manifest_sha256": imported.manifest_sha256,
        "objective": "Explain how Demo Project took shape.",
        "checkpoint": "2026-11-01T10:05:00Z",
        "gaps": ["The fixture has no production release evidence."],
        "episodes": [
            {"key": "intro", "purpose": "Introduce the original request.", "evidence_ids": ["parent-1:L1"]},
            {"key": "next", "purpose": "Describe the recorded planning step.", "evidence_ids": ["parent-1:L2"]},
        ],
    }


def _revision(series: dict, key: str, *, event_id: str | None = None, input_id: str | None = None) -> dict:
    return {
        "outline_id": series["outline_id"], "request_key": key, "expected_revision_id": None,
        "input_revision_id": input_id, "title": "A project takes shape",
        "body": "This was the project's next documented step.",
        "claims": [{"text": "A request was recorded.", "evidence_ids": [event_id]}] if event_id else [],
    }


@pytest.mark.parametrize("primary_outcome", ["rate_limited", "billing_blocked"])
def test_hosted_pilot_api_consent_failover_and_replay(
    tmp_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primary_outcome: str,
) -> None:
    from story import hosted_pilot

    calls = []

    def send(url, *, headers, payload):
        calls.append((url, headers, payload))
        if url.startswith("https://openrouter.ai/"):
            if primary_outcome == "billing_blocked":
                return {"provider": "Meta", "usage": {"cost": 0.001}}
            raise HTTPError(url, 429, "Rate limited", {}, BytesIO(b"{}"))
        output = {"title": "Project update", "body": "The original request was recorded.",
                  "claims": [{"text": "The original request was recorded.", "evidence_ids": ["e1"]}]}
        return {"modelVersion": "gemini-3.6-flash", "candidates": [{"finishReason": "STOP",
                 "content": {"parts": [{"text": json.dumps(output)}]}}]}

    monkeypatch.setattr(hosted_pilot, "_send_json", send)
    pilot = hosted_pilot.HostedPilot("demo-proj", openrouter_key="test-key", gemini_free_key="free-test-key")
    client = TestClient(create_app(tmp_db, hosted_pilot=pilot), base_url="http://localhost")
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    base = f"/api/projects/demo-proj/series/{series['series_id']}/episodes/intro"
    preview = client.get(f"{base}/generation-preview/canonical").json()
    request = {key: preview[key] for key in ("messages_sha256", "outline_id", "input_revision_id",
                                             "expected_revision_id")}
    request["request_key"] = "run-one"
    request["public_safe"] = True
    request["approved_routes"] = preview["hosted_routes"][:1]
    url = f"{base}/generate/canonical"
    assert client.post(url, json=request).status_code == 422
    assert not calls
    request["approved_routes"] = preview["hosted_routes"]
    consent = "/api/projects/demo-proj/series/hosted-consent"
    assert client.post(url, json=request).status_code == 422
    assert client.put(consent, json={"approved_routes": preview["hosted_routes"]}).status_code == 200
    assert TestClient(create_app(tmp_db)).post(url, json=request).status_code == 404
    assert client.post(url, json={**request, "messages_sha256": "0" * 64}).status_code == 409
    assert not calls
    response = client.post(url, json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "completed"
    assert [a["outcome"] for a in result["attempts"]] == [primary_outcome, "accepted"]
    assert [a["model_name"] for a in result["attempts"]] == ["meta/muse-ember-1.1:free", "gemini-3.6-flash"]
    assert calls[0][2]["provider"] == {"only": ["meta"], "allow_fallbacks": False,
                                      "max_price": {"prompt": 0, "completion": 0, "request": 0}}
    assert calls[1][1]["x-goog-api-key"] == "free-test-key"
    assert calls[0][2]["messages"][1]["content"] == calls[1][2]["contents"][0]["parts"][0]["text"]
    assert client.post(url, json=request).json() == result
    assert len(calls) == 2
    stored = canonical.inspect_revision(tmp_db, "demo-proj", series["series_id"], result["revision_id"])
    assert stored["status"] == "pending_review"


def test_hosted_retry_survives_restart_and_revocation(tmp_db, tmp_path, monkeypatch):
    from story import hosted_jobs, hosted_pilot

    now = [1000.0]
    monkeypatch.setattr(hosted_jobs, "time", lambda: now[0])
    monkeypatch.setattr(hosted_jobs, "POLL_SECONDS", 0.01)
    sends = []

    def send(url, *, headers, payload):
        sends.append(url)
        if now[0] < 1120 or "googleapis.com" in url:
            raise HTTPError(url, 429, "Rate limited", {"Retry-After": "120"}, BytesIO(b"{}"))
        output = {"title": "Project update", "body": "The original request was recorded.",
                  "claims": [{"text": "The original request was recorded.", "evidence_ids": ["e1"]}]}
        return {"provider": "Meta", "usage": {"cost": 0}, "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}

    monkeypatch.setattr(hosted_pilot, "_send_json", send)
    def setup():
        return hosted_pilot.HostedPilot("demo-proj", openrouter_key="test-key", gemini_free_key="free-test-key",
                                      max_requests_per_route=2)

    client = TestClient(create_app(tmp_db, hosted_pilot=setup()), base_url="http://localhost")
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    base = f"/api/projects/demo-proj/series/{series['series_id']}"
    consent = "/api/projects/demo-proj/series/hosted-consent"
    assert client.put(consent, json={"approved_routes": setup().destinations}).status_code == 200
    preview = client.get(f"{base}/episodes/intro/generation-preview/canonical").json()
    request = {key: preview[key] for key in ("messages_sha256", "outline_id", "input_revision_id",
                                             "expected_revision_id")}
    request.update(request_key="wait-then-retry", approved_routes=preview["hosted_routes"], public_safe=True)
    url = f"{base}/episodes/intro/generate/canonical"
    screen = client.get(f"/projects/demo-proj/series?series_id={series['series_id']}")
    assert "Revoke project consent" in screen.text and "Preview hosted request" in screen.text
    pending = client.post(url, json=request).json()
    assert pending["status"] == "retry_scheduled" and pending["retry_at"] == 1120
    assert len(sends) == 2
    now[0] = 1119
    assert hosted_jobs.work_one(tmp_db, setup()) is None
    now[0] = 1120
    with TestClient(create_app(tmp_db, hosted_pilot=setup()), base_url="http://localhost") as restarted:
        deadline = monotonic() + 3
        while True:
            resumed = restarted.get(f"{base}/generation-runs/wait-then-retry").json()
            if resumed["status"] == "completed" or monotonic() >= deadline:
                break
            sleep(0.01)
    assert resumed["status"] == "completed" and len(sends) == 3
    status = client.get("/api/projects/demo-proj/series/hosted-quota").json()["routes"]
    assert status[0]["requests"] == 2 and status[0]["blocked_by"] == "quota_wait"
    assert status[0]["reserved_tokens"] > 7200
    path = f"{base}/episodes/intro/generation-preview/canonical"
    new = client.get(path).json()
    request.update(request_key="revoked-job", expected_revision_id=new["expected_revision_id"])
    pending = client.post(url, json=request).json()
    assert pending["status"] == "retry_scheduled" and len(sends) == 4
    assert client.delete(consent).status_code == 200
    assert client.put(consent, json={"approved_routes": setup().destinations}).status_code == 200
    now[0] = 1250
    assert hosted_jobs.work_one(tmp_db, setup()) is None
    assert len(sends) == 4
    stopped = client.get(f"{base}/generation-runs/revoked-job").json()
    assert stopped["status"] == "consent_revoked" and stopped["revision_id"] is None


def test_remote_worker_finishes_one_deferred_draft_with_the_selected_free_backup(tmp_db, tmp_path, monkeypatch):
    from story import hosted_jobs, hosted_pilot
    from story.access import OwnerAccess, hash_password

    project = "demo-proj"
    series = canonical.save_outline(tmp_db, project, canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    series_id = series["series_id"]
    saved = canonical.save_revision(tmp_db, project, series_id, "intro", "canonical",
        canonical.RevisionInput(**_revision(series, "source", event_id="parent-1:L1")))
    canonical.review_revision(tmp_db, project, series_id, saved["revision_id"], canonical.ReviewInput(
        decision="approved", expected_content_hash=saved["content_hash"]), actor="fixture-owner")

    env = {
        "STORY_HOSTED_PROJECTS": project, "OPENROUTER_API_KEY": "fixture-meta",
        "STORY_GEMINI_FREE_API_KEY": "fixture-google", "STORY_GEMINI_FREE_MODEL": "gemini-4-hydrogen",
        "STORY_GEMINI_FREE_VERIFIED_UNTIL": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    legacy = hosted_pilot.HostedPilot(project, openrouter_key="fixture-meta", gemini_free_key="fixture-google")
    hosted_jobs.project_consent(tmp_db, legacy, project, hosted_jobs.ConsentInput(approved_routes=legacy.destinations))
    pilot = hosted_pilot.HostedPilot.from_environment()
    assert pilot.destinations[-1] == "gemini:gemini-4-hydrogen"
    assert not hosted_jobs.project_consent(tmp_db, pilot, project)["granted"]

    calls = []
    def send(url, *, headers, payload):
        calls.append((url, payload))
        if "openrouter.ai" in url:
            short = {"title": "Project update", "body": "The original request was recorded.", "is_thread": False}
            return {"provider": "Meta", "usage": {"cost": 0}, "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(short)}}]}
        assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
        output = {"title": "Project update", "is_thread": False, "body": (
            "Quick update on the project. This was its next documented step, and the original request is on record. "
            "That gives us something concrete to start from. What would you want clarified about the request before "
            "you moved on to the next step? If any part of it seems unclear, let us know what you would ask about.")}
        return {"modelVersion": "gemini-4-hydrogen", "candidates": [{"finishReason": "STOP",
                 "content": {"parts": [{"text": json.dumps(output)}]}}]}

    monkeypatch.setattr(hosted_pilot, "_send_json", send)
    origin = "https://story.example"
    worker = "a-fictional-worker-secret-of-sufficient-length"
    browser = TestClient(create_app(tmp_db, hosted_pilot=pilot, worker_token=worker,
                        access=OwnerAccess(origin, hash_password("a private fixture passphrase"))), base_url=origin)
    headers = {"Origin": origin}
    assert browser.post("/sign-in", data={"password": "a private fixture passphrase"},
                        headers=headers, follow_redirects=False).status_code == 303
    root = f"/api/projects/{project}/series"
    assert browser.put(f"{root}/hosted-consent", headers=headers,
                       json={"approved_routes": pilot.destinations}).status_code == 200
    base = f"{root}/{series_id}/episodes/intro"
    preview = browser.get(f"{base}/generation-preview/discord").json()
    request = {name: preview[name] for name in ("messages_sha256", "outline_id", "input_revision_id", "expected_revision_id")}
    request.update(request_key="scheduled-release-check", approved_routes=pilot.destinations, public_safe=True)
    queued = browser.post(f"{base}/generate/discord?defer=true", headers=headers, json=request).json()
    assert queued["status"] == "queued" and not calls

    machine = TestClient(browser.app, base_url=origin)
    credentials = {"Authorization": f"Bearer {worker}"}
    assert machine.post("/internal/jobs/tick", headers=credentials).json()["generation"] == "completed"
    assert machine.post("/internal/jobs/tick", headers=credentials).json()["generation"] is None
    result = browser.get(f"{root}/{series_id}/generation-runs/scheduled-release-check").json()
    assert [(attempt["model_name"], attempt["outcome"]) for attempt in result["attempts"]] == [
        ("meta/muse-ember-1.1:free", "invalid_output"), ("gemini-4-hydrogen", "accepted")]
    assert calls[0][1]["messages"][1]["content"] == calls[1][1]["contents"][0]["parts"][0]["text"]
    replay = browser.post(f"{base}/generate/discord", headers=headers, json=request).json()
    assert replay == result and len(calls) == 2
    revisions = canonical.get_series(tmp_db, project, series_id)["revisions"]
    assert [(item["platform"], item["status"]) for item in revisions] == [
        ("canonical", "approved"), ("discord", "pending_review")]
    assert revisions[1]["input_revision_id"] == saved["revision_id"]


def test_free_backup_rejects_an_unverified_model(monkeypatch):
    from story.hosted_pilot import HostedPilot

    monkeypatch.setenv("STORY_HOSTED_PROJECTS", "demo-proj")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-meta")
    monkeypatch.setenv("STORY_GEMINI_FREE_API_KEY", "fixture-google")
    monkeypatch.setenv("STORY_GEMINI_FREE_VERIFIED_UNTIL", (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
    monkeypatch.setenv("STORY_GEMINI_FREE_MODEL", "gemini-4-carbon")
    with pytest.raises(ValueError, match="free Gemini model"):
        HostedPilot.from_environment()


def test_hosted_concurrent_requests_reserve_only_one_slot_per_route(tmp_db, tmp_path, monkeypatch):
    from story import hosted_pilot

    calls = []
    rendezvous = Barrier(2, timeout=5)

    def send(url, *, headers, payload):
        calls.append(url)
        rendezvous.wait()
        output = {"title": "Project update", "body": "The original request was recorded.",
                  "claims": [{"text": "The original request was recorded.", "evidence_ids": ["e1"]}]}
        if "openrouter.ai" in url:
            return {"provider": "Meta", "usage": {"cost": 0}, "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}
        return {"modelVersion": "gemini-3.6-flash", "candidates": [{"finishReason": "STOP",
                 "content": {"parts": [{"text": json.dumps(output)}]}}]}

    monkeypatch.setattr(hosted_pilot, "_send_json", send)
    pilot = hosted_pilot.HostedPilot("demo-proj", openrouter_key="test-key", gemini_free_key="free-test-key",
                                   max_requests_per_route=1)
    client = TestClient(create_app(tmp_db, hosted_pilot=pilot), base_url="http://localhost")
    outline = canonical.OutlineInput(**_outline(tmp_db, tmp_path))
    ids = [canonical.save_outline(tmp_db, "demo-proj", outline)["series_id"] for _ in range(2)]
    assert client.put("/api/projects/demo-proj/series/hosted-consent",
                      json={"approved_routes": pilot.destinations}).status_code == 200

    def generate_for(series):
        base = f"/api/projects/demo-proj/series/{series}/episodes/intro"
        preview = client.get(f"{base}/generation-preview/canonical").json()
        body = {key: preview[key] for key in ("messages_sha256", "outline_id", "input_revision_id",
                                              "expected_revision_id")}
        body.update(request_key="concurrent", approved_routes=preview["hosted_routes"], public_safe=True)
        return client.post(f"{base}/generate/canonical", json=body).json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(generate_for, ids))
    assert [r["status"] for r in results] == ["completed", "completed"]
    assert sorted(calls) == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent",
        hosted_pilot._OPENROUTER_URL,
    ]


def test_revoking_consent_discards_in_flight_response(tmp_db, tmp_path, monkeypatch):
    from story import hosted_pilot

    sent, release = Event(), Event()

    def send(url, *, headers, payload):
        assert url == hosted_pilot._OPENROUTER_URL
        sent.set()
        assert release.wait(5)
        output = {"title": "Project update", "body": "The original request was recorded.",
                  "claims": [{"text": "The original request was recorded.", "evidence_ids": ["e1"]}]}
        return {"provider": "Meta", "usage": {"cost": 0}, "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}

    monkeypatch.setattr(hosted_pilot, "_send_json", send)
    pilot = hosted_pilot.HostedPilot("demo-proj", openrouter_key="test-key", gemini_free_key="free-test-key")
    client = TestClient(create_app(tmp_db, hosted_pilot=pilot), base_url="http://localhost")
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    root = "/api/projects/demo-proj/series"
    base = f"{root}/{series['series_id']}/episodes/intro"
    assert client.put(f"{root}/hosted-consent", json={"approved_routes": pilot.destinations}).status_code == 200
    preview = client.get(f"{base}/generation-preview/canonical").json()
    request = {key: preview[key] for key in ("messages_sha256", "outline_id", "input_revision_id",
                                             "expected_revision_id")}
    request.update(request_key="revoked-in-flight", approved_routes=preview["hosted_routes"], public_safe=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.post, f"{base}/generate/canonical", json=request)
        try:
            assert sent.wait(5)
            assert client.delete(f"{root}/hosted-consent").status_code == 200
        finally:
            release.set()
        result = future.result().json()
    assert result["status"] == "consent_revoked" and result["revision_id"] is None
    assert [attempt["outcome"] for attempt in result["attempts"]] == ["interrupted"]
    assert client.get(f"{root}/hosted-quota").json()["routes"][0]["requests"] == 1


def test_local_series_api_preserves_history_and_flags_dependent_edits(
    client: TestClient, tmp_db: Path, tmp_path: Path
) -> None:
    outline = _outline(tmp_db, tmp_path)
    base = "/api/projects/demo-proj/series"
    suggestion = client.post(f"{base}/suggest-outline")
    assert suggestion.status_code == 200, suggestion.text
    assert suggestion.json()["manifest_sha256"] == outline["manifest_sha256"]
    assert suggestion.json()["episodes"]
    assert client.post(f"{base}/suggest-outline").json() == suggestion.json()
    assert client.get(base).json() == {"series": []}
    invalid = {**outline, "episodes": [{"key": "bad", "purpose": "Wrong evidence", "evidence_ids": ["other:L1"]}]}
    assert client.post(base, json=invalid).status_code == 422
    created = client.post(base, json=outline)
    assert created.status_code == 201, created.text
    series = created.json()
    path = f"{base}/{series['series_id']}"
    ui = f"/projects/demo-proj/series?series_id={series['series_id']}"
    assert "Suggest from imported history" in client.get("/projects/demo-proj/series").text
    initial_screen = client.get(ui)
    assert initial_screen.status_code == 200
    assert "Selected evidence" in initial_screen.text
    assert "<script>alert('xss')</script>" not in initial_screen.text
    assert client.get(base).json()["series"][0]["series_id"] == series["series_id"]
    assert client.get(path.replace("demo-proj", "another-project")).status_code == 404

    def save(episode: str, platform: str, request: dict) -> dict:
        response = client.post(f"{path}/episodes/{episode}/revisions/{platform}", json=request)
        assert response.status_code == 200, response.text
        return response.json()

    def review(revision: dict, decision: str = "approved"):
        return client.post(
            f"{path}/revisions/{revision['revision_id']}/review",
            json={"decision": decision, "expected_content_hash": revision["content_hash"]},
        )

    first = _revision(series, "first", event_id="parent-1:L1")
    next_url = f"{path}/episodes/next/revisions/canonical"
    assert client.post(next_url, json=_revision(series, "next", event_id="parent-1:L2")).status_code == 409
    intro = save("intro", "canonical", first)
    assert save("intro", "canonical", first)["revision_id"] == intro["revision_id"]
    first_url = f"{path}/episodes/intro/revisions/canonical"
    assert client.post(first_url, json={**first, "body": "Changed retry"}).status_code == 409
    assert client.get(f"{path}/episodes/intro/generation-preview/reddit").status_code == 409
    assert review(intro).status_code == 200
    preview = client.get(f"{path}/episodes/next/generation-preview/canonical")
    assert preview.status_code == 200
    assert preview.json()["input_revision_id"] == intro["revision_id"]
    preview_context = json.loads(preview.json()["messages"][1]["content"])
    assert [item["id"] for item in preview_context["evidence"]] == ["e1"]
    assert preview.json()["local_evidence_ids"] == {"e1": "parent-1:L2"}
    assert "parent-1:L2" not in preview.json()["messages"][1]["content"]
    assert preview_context["already_told"] == ["A request was recorded."]
    next_episode = save("next", "canonical", _revision(
        series, "next", input_id=intro["revision_id"], event_id="parent-1:L2"
    ))
    assert review(next_episode).status_code == 200
    copies = {}
    for episode, parent in (("intro", intro), ("next", next_episode)):
        for platform in ("x", "reddit", "discord"):
            variant_request = _revision(series, f"{episode}-{platform}", input_id=parent["revision_id"])
            variant = save(episode, platform, variant_request)
            copies[episode, platform] = variant
            export_url = f"{path}/revisions/{variant['revision_id']}/export"
            assert client.get(export_url).status_code == 409
            assert review(variant).status_code == 200
            assert client.get(export_url).json()["body"] == variant_request["body"]

    x_before = f"{path}/revisions/{copies['intro', 'x']['revision_id']}/export"
    extended = client.post(f"{path}/outline", json={
        **outline, "checkpoint": "2026-11-02T10:05:00Z", "expected_outline_id": series["outline_id"],
        "episodes": outline["episodes"] + [
            {"key": "later", "purpose": "Inspect the remaining gaps.", "evidence_ids": ["sub-1:L1"]},
        ],
    })
    assert extended.status_code == 201
    assert client.get(x_before).status_code == 200
    series = extended.json()
    old_reddit = copies["intro", "reddit"]
    publication_url = f"{path}/revisions/{old_reddit['revision_id']}/publication"
    publication = {
        "destination": "Project discussion", "published_at": "2026-11-02T12:00:00Z",
        "expected_content_hash": old_reddit["content_hash"], "public_url": "https://example.org/posted",
    }
    assert client.get(f"{path}/publications").json() == {"publications": []}
    recorded = client.post(publication_url, json=publication)
    assert recorded.status_code == 201, recorded.text
    assert client.post(publication_url, json=publication).json() == recorded.json()
    edited_reddit = save("intro", "reddit", {
        **_revision(series, "reddit-edit", input_id=intro["revision_id"]),
        "expected_revision_id": old_reddit["revision_id"], "body": "I revised the explanation for Reddit readers.",
    })
    assert review(old_reddit).status_code == 409
    assert review(edited_reddit, "changes_requested").status_code == 200
    assert review(edited_reddit).status_code == 409
    assert client.get(f"{path}/revisions/{copies['intro', 'x']['revision_id']}/export").status_code == 200
    assert client.get(f"{path}/revisions/{edited_reddit['revision_id']}").json()["diff"]

    second = {
        **first, "outline_id": series["outline_id"],
        "request_key": "edited-intro", "expected_revision_id": intro["revision_id"],
    }
    assert save("intro", "canonical", second)["content_hash"] == intro["content_hash"]
    assert review(intro).status_code == 409
    view = client.get(path).json()
    revisions = {record["revision_id"]: record for record in view["revisions"]}
    assert revisions[next_episode["revision_id"]]["stale_reason"] == "predecessor_changed"
    assert revisions[copies["next", "x"]["revision_id"]]["stale_reason"] == "canonical_changed"
    retained = client.get(f"{path}/revisions/{copies['intro', 'x']['revision_id']}").json()
    assert retained["decision"] == "approved"
    assert retained["content"]["body"] == copies["intro", "x"]["content"]["body"]
    assert client.get(f"{path}/revisions/{retained['revision_id']}/export").status_code == 409
    assert client.get(f"{path}/publications").json()["publications"][0]["receipt_id"] == recorded.json()["receipt_id"]
    assert "Recorded publications" in client.get(ui).text


def test_concurrent_review_has_one_committed_decision(tmp_db: Path, tmp_path: Path) -> None:
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    revision = canonical.save_revision(
        tmp_db, "demo-proj", series["series_id"], "intro", "canonical",
        canonical.RevisionInput(**_revision(series, "first", event_id="parent-1:L1")),
    )
    same_time = Barrier(2)

    def review(decision: str) -> str:
        same_time.wait(timeout=5)
        try:
            canonical.review_revision(
                tmp_db, "demo-proj", series["series_id"], revision["revision_id"],
                canonical.ReviewInput(decision=decision, expected_content_hash=revision["content_hash"]),
                actor="local-author",
            )
        except canonical.StoryConflict:
            return "conflict"
        return "committed"

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(review, ["approved", "rejected"])) == ["committed", "conflict"]


def test_source_correction_requires_new_outline_and_preserves_old_evidence(tmp_db: Path, tmp_path: Path) -> None:
    outline = _outline(tmp_db, tmp_path)
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**outline))
    episode = canonical.save_revision(
        tmp_db, "demo-proj", series["series_id"], "intro", "canonical",
        canonical.RevisionInput(**_revision(series, "first", event_id="parent-1:L1")),
    )
    replacement = build_pka_export(
        tmp_path / "corrected", sessions_spec=[{
            "session_id": "parent-1", "title": "Corrected story source", "events": [{
                "project_id": "demo-proj", "conversation_id": "parent-1", "event_id": "parent-1:L1",
                "sequence_number": 1, "original_type": "USER_INPUT", "role": "user",
                "content_type": "user_message", "content": "Corrected request",
                "source_reference": "sessions/parent-1/raw/transcript_full.jsonl#L1",
            }],
        }],
    )
    imported = import_pka_export(tmp_db, replacement)
    assert imported.status == "SUCCESS"
    stored = canonical.inspect_revision(tmp_db, "demo-proj", series["series_id"], episode["revision_id"])
    assert stored["stale_reason"] == "source_changed"
    old = canonical.get_outline(tmp_db, "demo-proj", series["series_id"], series["outline_id"])
    assert old["outline"]["evidence"]["parent-1:L1"]["content"].startswith("Build the feature")
    page = TestClient(create_app(tmp_db)).get(
        "/projects/demo-proj/series", params={"series_id": series["series_id"]},
    )
    assert page.status_code == 200
    assert "Changed outline evidence" in page.text
    assert "Saved evidence" in page.text and "Build the feature" in page.text
    assert "Current imported evidence" in page.text and "Corrected request" in page.text
    assert "This record is absent from the current import." in page.text
    update = canonical.OutlineUpdate(**{
        **outline, "episodes": outline["episodes"][:1], "manifest_sha256": imported.manifest_sha256,
        "expected_outline_id": series["outline_id"],
    })
    revised = canonical.save_outline(tmp_db, "demo-proj", update, series_id=series["series_id"])
    assert revised["version"] == 2
    assert revised["outline"]["evidence"]["parent-1:L1"]["content"] == "Corrected request"
    assert revised["outline"]["episodes"][0]["key"] == "intro"
    with pytest.raises(canonical.StoryConflict):
        canonical.save_outline(tmp_db, "demo-proj", update, series_id=series["series_id"])


def test_preview_redacts_editor_text_and_hides_unclosed_thinking(tmp_db: Path, tmp_path: Path) -> None:
    outline = _outline(tmp_db, tmp_path)
    outline["objective"] += " api_key=private-token"
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**outline))
    request = _revision(series, "intro", event_id="parent-1:L1")
    request["body"] = "The original request was recorded. password=private-value <thinking> unfinished note"
    intro = canonical.save_revision(
        tmp_db, "demo-proj", series["series_id"], "intro", "canonical", canonical.RevisionInput(**request)
    )
    canonical.review_revision(
        tmp_db, "demo-proj", series["series_id"], intro["revision_id"],
        canonical.ReviewInput(decision="approved", expected_content_hash=intro["content_hash"]), actor="local-author",
    )
    preview = canonical.preview_generation(tmp_db, "demo-proj", series["series_id"], "intro", "reddit")
    assert preview == canonical.preview_generation(tmp_db, "demo-proj", series["series_id"], "intro", "reddit")
    outgoing = preview["messages"][1]["content"]
    assert "private-token" not in outgoing and "private-value" not in outgoing and "unfinished note" not in outgoing
    assert "original request" in outgoing
    context = json.loads(outgoing)
    assert context["unrelated_format_example"] == canonical.PLATFORM_FORMAT_EXAMPLES["reddit"]


def test_offline_generation_falls_back_and_saves_only_the_unfinished_revision(tmp_db: Path, tmp_path: Path) -> None:
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**_outline(tmp_db, tmp_path)))
    series_id = series["series_id"]
    project_id = "demo-proj"
    calls = []

    class RateLimited(SyntheticMockAdapter):
        model_name = "test-primary"

        def generate(self, system_prompt: str, user_prompt: str):
            calls.append(self.model_name)
            raise ProviderRateLimitError("synthetic rate limit")

    class RecordingMock(SyntheticMockAdapter):
        model_name = "test-backup"

        def generate(self, system_prompt: str, user_prompt: str):
            calls.append(self.model_name)
            return super().generate(system_prompt, user_prompt)

    def run(episode_key, platform, key, routes):
        preview = canonical.preview_generation(tmp_db, project_id, series_id, episode_key, platform)
        request = generation.GenerationInput(
            request_key=key, messages_sha256=preview["messages_sha256"], outline_id=preview["outline_id"],
            expected_revision_id=preview["expected_revision_id"], input_revision_id=preview["input_revision_id"],
        )
        outcome = generation.generate_offline(tmp_db, project_id, series_id, episode_key, platform, request, routes)
        count = len(calls)
        assert generation.generate_offline(
            tmp_db, project_id, series_id, episode_key, platform, request, routes
        ) == outcome
        assert len(calls) == count
        return outcome

    def approve(outcome):
        assert outcome["status"] == "completed", outcome
        revision = canonical.inspect_revision(tmp_db, project_id, series_id, outcome["revision_id"])
        canonical.review_revision(
            tmp_db, project_id, series_id, revision["revision_id"],
            canonical.ReviewInput(decision="approved", expected_content_hash=revision["content_hash"]),
            actor="local-author",
        )

    for episode_key in ("intro", "next"):
        valid = {
            "title": "What changed",
            "body": "The project reached a documented planning step.",
            "claims": [{"text": "There is a record from the project.", "evidence_ids": ["e1"]}],
        }
        outcome = run(episode_key, "canonical", f"{episode_key}-canonical", [RateLimited(), RecordingMock(valid)])
        assert [attempt["outcome"] for attempt in outcome["attempts"]] == ["rate_limited", "accepted"]
        approve(outcome)
        for platform in ("x", "reddit", "discord"):
            platform_copy = {"title": "Project update", "body": "The project reached a documented step.", "is_thread": False}
            outcome = run(episode_key, platform, f"{episode_key}-{platform}", [RecordingMock(platform_copy)])
            approve(outcome)

    bad = {"title": "Project update", "body": "The project now has 87,000 users.", "is_thread": False}
    failure = run("next", "reddit", "bad-number", [RecordingMock(bad), RateLimited()])
    assert failure["status"] == "failed" and failure["revision_id"] is None
    assert [attempt["outcome"] for attempt in failure["attempts"]] == ["invalid_output", "rate_limited"]
    assert len(canonical.get_series(tmp_db, project_id, series_id)["revisions"]) == 8


def test_generated_grounding_catches_specifics_and_x_checks_exact_public_segments() -> None:
    evidence = "A disk checkpoint restored waiting jobs. An atomic conditional update stopped duplicate claims."
    assert not uncovered_details("I added a disk checkpoint to restore waiting jobs.", evidence)
    assert set(uncovered_details("I added a JSONL journal and called os.fsync.", evidence)) == {"JSONL", "os.fsync"}
    assert uncovered_details("I ran `UPDATE jobs SET status = 'claimed'`.", evidence)
    assert uncovered_details("The duplicate claim appeared in the logs.", evidence) == ["the logs"]
    assert count_x_weighted_chars("cafe\u0301") == 4
    assert count_x_weighted_chars("ア") == 2
    assert count_x_weighted_chars("https://example.org.") == 24
    assert validate_generated_platform("x", "Internal title", "a" * 280, is_thread=False)["valid"]
    assert not validate_generated_platform("x", "Internal title", "a" * 281, is_thread=False)["valid"]
    body = "a" * 279 + "\n---\n" + "b" * 280 + " "
    assert not validate_generated_platform("x", "", body, is_thread=True)["valid"]
    assert not validate_generated_platform("x", "", "one\n---\n\n---\ntwo", is_thread=True)["valid"]
    original = {"title": "", "body": "one\n---\ntwo"}
    assert normalize_model_thread_flag("x", original) == {**original, "is_thread": True}
    assert "is_thread" not in original
    contradictory = {**original, "is_thread": False}
    assert normalize_model_thread_flag("x", contradictory) == contradictory
    for platform, example in canonical.PLATFORM_FORMAT_EXAMPLES.items():
        assert validate_generated_platform(
            platform, example["title"], example["body"], is_thread=example["is_thread"]
        )["valid"]
    assert 100 <= len(canonical.PLATFORM_FORMAT_EXAMPLES["reddit"]["body"].split()) <= 160
    assert 50 <= len(canonical.PLATFORM_FORMAT_EXAMPLES["discord"]["body"].split()) <= 80

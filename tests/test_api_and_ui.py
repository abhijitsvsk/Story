"""Tests for FastAPI JSON endpoints, HTML pages, and safe XSS-escaped rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from story import __main__ as cli
from story.hosted_pilot import HostedPilot
from tests.conftest import build_pka_export


def test_api_import_and_explore_routes(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}

    export_dir = build_pka_export(tmp_path)
    resp = client.post("/api/import", json={"export_path": str(export_dir)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "SUCCESS"
    assert body["event_count"] == 3

    projects_resp = client.get("/api/projects")
    assert projects_resp.status_code == 200
    assert len(projects_resp.json()["projects"]) == 1

    proj_resp = client.get("/api/projects/demo-proj")
    assert proj_resp.status_code == 200
    assert len(proj_resp.json()["conversations"]) == 2

    conv_resp = client.get("/api/conversations/parent-1")
    assert conv_resp.status_code == 200
    assert conv_resp.json()["conversation"]["conversation_id"] == "parent-1"

    events_resp = client.get("/api/conversations/parent-1/events?page=1&page_size=1")
    assert events_resp.status_code == 200
    ev_data = events_resp.json()
    assert ev_data["total"] == 2
    assert ev_data["total_pages"] == 2
    assert len(ev_data["events"]) == 1


def test_api_import_returns_400_on_invalid_export(client: TestClient, tmp_path: Path) -> None:
    resp = client.post("/api/import", json={"export_path": str(tmp_path / "does-not-exist")})
    assert resp.status_code == 400
    assert resp.json()["status"] == "FAILED"
    assert len(resp.json()["issues"]) >= 1


def test_ui_renders_pages_and_escapes_untrusted_content(client: TestClient, tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    post_resp = client.post("/import", data={"export_path": str(export_dir)})
    assert post_resp.status_code == 200
    assert "Demo Project" in post_resp.text

    proj_page = client.get("/projects/demo-proj")
    assert proj_page.status_code == 200
    assert "Parent Session" in proj_page.text
    assert "Subagent" in proj_page.text

    timeline_page = client.get("/conversations/parent-1")
    assert timeline_page.status_code == 200
    # Raw <script> must be escaped, never rendered unescaped
    assert "<script>alert('xss')</script>" not in timeline_page.text
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in timeline_page.text
    assert "unverified" in timeline_page.text.lower()

    sub_page = client.get("/conversations/sub-1")
    assert sub_page.status_code == 200
    assert "Ambiguous / Review Needed" in sub_page.text
    assert "AMBIGUOUS_GENERIC_EVENT" in sub_page.text


def test_series_outline_editor_exposes_form_controls_for_an_imported_project(client, tmp_path):
    export_dir = build_pka_export(tmp_path)
    assert client.post("/import", data={"export_path": str(export_dir)}).status_code == 200

    page = client.get("/projects/demo-proj/series")

    assert page.status_code == 200
    assert 'id="outline-objective"' in page.text
    assert 'id="outline-episode-template"' in page.text
    assert 'id="outline-evidence-choices"' in page.text
    assert "Outline JSON" not in page.text


def test_canonical_editor_exposes_evidence_linked_claim_controls(client, tmp_path):
    export_dir = build_pka_export(tmp_path)
    assert client.post("/import", data={"export_path": str(export_dir)}).status_code == 200
    endpoint = "/api/projects/demo-proj/series"
    outline = client.post(f"{endpoint}/suggest-outline").json()
    series = client.post(endpoint, json=outline).json()

    page = client.get("/projects/demo-proj/series", params={"series_id": series["series_id"]})

    assert page.status_code == 200
    assert 'id="canonical-claim-template"' in page.text
    assert 'name="claim-evidence"' in page.text
    assert "Claims and evidence IDs (JSON)" not in page.text


def test_saved_series_offers_a_reviewable_append_when_the_project_source_changes(client, tmp_path):
    export_dir = build_pka_export(tmp_path)
    assert client.post("/import", data={"export_path": str(export_dir)}).status_code == 200
    endpoint = "/api/projects/demo-proj/series"
    outline = client.post(f"{endpoint}/suggest-outline").json()
    series = client.post(endpoint, json=outline).json()
    changed_export = build_pka_export(tmp_path / "updated", project_name="Updated project")
    assert client.post("/import", data={"export_path": str(changed_export)}).status_code == 200

    page = client.get("/projects/demo-proj/series", params={"series_id": series["series_id"]})

    assert page.status_code == 200
    assert "New source was imported" in page.text
    assert "Review later history" in page.text
    assert "Changes before saving" in page.text


def test_unauthenticated_story_cannot_bind_to_a_public_interface(monkeypatch, tmp_db, capsys):
    monkeypatch.setattr(HostedPilot, "from_environment", classmethod(lambda cls: None))
    calls = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))

    with pytest.raises(SystemExit) as rejected:
        cli.main(["serve", "--host", "0.0.0.0", "--db", str(tmp_db)])

    assert rejected.value.code == 2
    assert "loopback" in capsys.readouterr().err
    assert calls == []
    assert cli.main(["serve", "--db", str(tmp_db)]) == 0
    assert calls[0]["host"] == "127.0.0.1"

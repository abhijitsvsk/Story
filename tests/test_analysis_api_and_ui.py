"""Tests for Phase 5 analysis API endpoints, HTML UI routes, and safe rendering."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import build_pka_export


def test_analysis_api_endpoints_and_mode_toggle(client: TestClient, tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    imp = client.post("/api/import", json={"export_path": str(export_dir)})
    assert imp.status_code == 200

    # Trigger analysis
    an_resp = client.post("/api/projects/demo-proj/analyze", json={})
    assert an_resp.status_code == 200
    an_data = an_resp.json()
    assert an_data["status"] == "SUCCESS"
    assert an_data["event_count"] == 3
    assert an_data["episode_count"] == 2
    assert an_data["candidate_count"] >= 1

    # Re-run should skip unchanged
    an_resp2 = client.post("/api/projects/demo-proj/analyze", json={})
    assert an_resp2.status_code == 200
    assert an_resp2.json()["status"] == "SKIPPED_UNCHANGED"

    # Analysis summary
    summary_resp = client.get("/api/projects/demo-proj/analysis")
    assert summary_resp.status_code == 200
    assert summary_resp.json()["summary"]["total_work_events"] == 3

    # Timeline
    tl_resp = client.get("/api/projects/demo-proj/timeline?page=1&page_size=1")
    assert tl_resp.status_code == 200
    tl = tl_resp.json()
    assert tl["total"] == 2
    assert tl["total_pages"] == 2
    ep_id = tl["episodes"][0]["episode_id"]

    # Episode detail
    ep_resp = client.get(f"/api/episodes/{ep_id}")
    assert ep_resp.status_code == 200
    assert ep_resp.json()["episode"]["episode_id"] == ep_id

    # Candidates
    cands_resp = client.get("/api/projects/demo-proj/candidates")
    assert cands_resp.status_code == 200
    cands = cands_resp.json()
    assert cands["total"] >= 1
    cand_id = cands["candidates"][0]["candidate_id"]

    # Candidate detail & evidence
    cand_resp = client.get(f"/api/candidates/{cand_id}")
    assert cand_resp.status_code == 200
    assert len(cand_resp.json()["candidate"]["evidence_references"]) >= 1

    # Mode toggle
    mode_resp = client.post("/api/projects/demo-proj/mode", json={"mode": "live"})
    assert mode_resp.status_code == 200
    assert mode_resp.json()["project"]["storytelling_mode"] == "live"

    bad_mode = client.post("/api/projects/demo-proj/mode", json={"mode": "invalid"})
    assert bad_mode.status_code == 400


def test_analysis_ui_routes_and_xss_escaping(client: TestClient, tmp_path: Path) -> None:
    export_dir = build_pka_export(tmp_path)
    client.post("/import", data={"export_path": str(export_dir)})

    # Run analysis via UI form
    run_page = client.post("/projects/demo-proj/analyze", data={"gap_threshold_seconds": "1800"})
    assert run_page.status_code == 200
    assert "Project Chronological Timeline" in run_page.text
    assert "Story Candidates" in run_page.text
    assert "SUCCESS" in run_page.text

    # Project page links to analysis
    proj_page = client.get("/projects/demo-proj")
    assert proj_page.status_code == 200
    assert "/projects/demo-proj/analysis" in proj_page.text

    # Candidate evidence viewer escapes <script>
    cands = client.get("/api/projects/demo-proj/candidates").json()["candidates"]
    cand_id = cands[0]["candidate_id"]
    cand_page = client.get(f"/candidates/{cand_id}")
    assert cand_page.status_code == 200
    assert "<script>alert('xss')</script>" not in cand_page.text
    assert "unverified transcript record" in cand_page.text.lower()

    # Episode viewer escapes <script>
    eps = client.get("/api/projects/demo-proj/timeline").json()["episodes"]
    ep_id = eps[0]["episode_id"]
    ep_page = client.get(f"/episodes/{ep_id}")
    assert ep_page.status_code == 200
    assert "<script>alert('xss')</script>" not in ep_page.text

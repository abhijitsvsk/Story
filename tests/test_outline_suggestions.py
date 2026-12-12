from datetime import datetime, timedelta, timezone
from hashlib import sha256

from story import canonical, generation
from story.ai_provider import SyntheticMockAdapter
from story.importer import import_pka_export
from tests.conftest import build_pka_export


def _session(session, records, parent=None):
    events = []
    for i, (minute, kind, role, content, *extra) in enumerate(records, 1):
        digest = sha256(f"{session}:{i}".encode()).hexdigest()
        event_type = {"user": "USER_INPUT", "tool": "TOOL_RESULT"}.get(role, "PLANNER_RESPONSE")
        events.append({
            "schema_version": "1.0.0", "project_id": "demo-proj", "conversation_id": session,
            "parent_conversation_id": parent, "is_subagent": parent is not None, "event_id": f"{session}:L{i}",
            "sequence_number": i, "source_line_number": i, "step_index": i - 1,
            "timestamp": minute if isinstance(minute, str) or minute is None else (
                datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)
            ).isoformat(),
            "source": role.upper(), "original_type": event_type, "role": role, "content_type": kind,
            "classification_confidence": "high", "content": content, "tool_calls": extra[0] if extra else [],
            "has_thinking": False, "source_reference": f"sessions/{session}/raw/transcript_full.jsonl#L{i}",
            "source_line_sha256": digest, "content_hash": digest, "attachment_references": [], "warnings": [],
        })
    return {"session_id": session, "parent_conversation_id": parent, "is_subagent": parent is not None,
            "title": session, "events": events}


def test_outline_groups_linked_work_and_preserves_failed_tests_and_uncertainty(client, tmp_db, tmp_path):
    report = "Everything was implemented, verified, deployed and released."
    sessions = [
        _session("parent", [
            (1, "user_message", "user", "Build a job runner to export reports."),
            (3, "user_message", "user", "I decided to checkpoint on enqueue because waiting jobs vanished."),
            (4, "assistant_message", "assistant", report),
        ]),
        _session("worker", [
            (2, "assistant_message", "assistant", "Running checks.", [{"name": "run_command", "args": {"command": "pytest"}}]),
            (2, "tool_result", "tool", "2 passed, 1 failed"),
        ], parent="parent"),
        _session("unrelated", [
            (5, "assistant_message", "assistant", report),
            (None, "user_message", "user", "Explore a separate dashboard."),
        ]),
    ]
    assert import_pka_export(tmp_db, build_pka_export(tmp_path, sessions_spec=sessions)).status == "SUCCESS"
    url = "/api/projects/demo-proj/series/suggest-outline?include_review=true"
    response = client.post(url)
    assert response.status_code == 200, response.text
    result = response.json()
    assert client.post(url).json() == result
    outline, review = result["outline"], result["review"]
    assert [ep["evidence_ids"] for ep in outline["episodes"]] == [
        ["parent:L1", "worker:L1", "worker:L2"], ["parent:L2"], ["unrelated:L2"],
    ]
    claims = {claim["evidence_ids"][0]: claim for claim in review["claims"]}
    assert (claims["worker:L1"]["stage"], claims["worker:L1"]["outcome"]) == ("ATTEMPTED", None)
    assert (claims["worker:L2"]["stage"], claims["worker:L2"]["outcome"]) == ("TESTED", "failed")
    assert claims["worker:L2"]["related_attempt_id"] == "worker:L1"
    assert claims["worker:L2"]["attempt_link_confidence"] == "inferred"
    assert claims["unrelated:L2"]["timestamp"] is None
    assert claims["parent:L3"]["stage"] == "DISCUSSED"
    assert claims["parent:L3"]["evidence_ids"] == ["parent:L3", "unrelated:L1"]
    assert review["completion"] == "unconfirmed"

    base = "/api/projects/demo-proj/series"
    response = client.post(base, json=outline)
    assert response.status_code == 201, response.text
    series = response.json()["series_id"]
    first, second, _ = [ep["key"] for ep in outline["episodes"]]
    series_url = f"{base}/{series}"
    assert client.get(f"{series_url}/episodes/{second}/generation-preview/canonical").status_code == 409

    def generate(episode, text):
        preview = client.get(f"{series_url}/episodes/{episode}/generation-preview/canonical").json()
        request = generation.GenerationInput(request_key=episode, **{
            field: preview[field] for field in ("messages_sha256", "outline_id", "expected_revision_id", "input_revision_id")
        })
        result = generation.generate_offline(tmp_db, "demo-proj", series, episode, "canonical", request, [
            SyntheticMockAdapter({"title": "Recorded development step", "body": text,
                                  "claims": [{"text": text, "evidence_ids": ["e1"]}]}),
        ])
        assert result["status"] == "completed", result
        return canonical.inspect_revision(tmp_db, "demo-proj", series, result["revision_id"])

    opening = generate(first, "The project started with a request to build a job runner.")
    assert opening["content"]["claims"][0]["evidence_ids"] == ["parent:L1"]
    assert client.post(f"{series_url}/revisions/{opening['revision_id']}/review", json={
        "decision": "approved", "expected_content_hash": opening["content_hash"],
    }).status_code == 200
    followup = generate(second, "The author decided to checkpoint on enqueue.")
    assert followup["input_revision_id"] == opening["revision_id"]
    assert followup["content"]["claims"][0]["evidence_ids"] == ["parent:L2"]


def test_recorded_release_requires_review_and_unknown_or_failed_stages_stay_visible(client, tmp_db, tmp_path):
    session = _session("delivery", [
        (1, "user_message", "user", "Prepare the report exporter."),
        (2, "tool_result", "tool", {"kind": "implementation", "outcome": "succeeded"}),
        (3, "tool_result", "tool", {"kind": "verification", "outcome": "failed"}),
        (4, "tool_result", "tool", {"kind": "deployment", "outcome": "succeeded"}),
        (5, "tool_result", "tool", {"kind": "release", "outcome": "succeeded", "receipt_id": "release-1"}),
    ])
    session["artifacts"] = [{"rel_path": "raw/artifacts/release.json", "sha256": "c" * 64, "size_bytes": 120}]
    session["events"][-1]["attachment_references"] = ["raw/artifacts/release.json", "missing.json"]
    assert import_pka_export(tmp_db, build_pka_export(tmp_path, sessions_spec=[session])).status == "SUCCESS"
    base = "/api/projects/demo-proj/series"
    result = client.post(f"{base}/suggest-outline?include_review=true").json()
    review = result["review"]
    claims = {claim["evidence_ids"][0]: claim for claim in review["claims"]}
    assert (claims["delivery:L2"]["stage"], claims["delivery:L2"]["outcome"]) == ("IMPLEMENTED", "succeeded")
    assert (claims["delivery:L3"]["stage"], claims["delivery:L3"]["outcome"]) == ("VERIFIED", "failed")
    assert (claims["delivery:L4"]["stage"], claims["delivery:L4"]["outcome"]) == ("ATTEMPTED", None)
    assert claims["delivery:L5"]["stage"] == "RELEASED"
    assert claims["delivery:L5"]["artifact_paths"] == ["raw/artifacts/release.json"]
    assert any("artifact" in link["reason"] for link in review["unresolved_links"] if link["event_id"] == "delivery:L5")
    assert review["completion"] == "review_required"
    assert client.get(base).json() == {"series": []}


def test_sparse_outline_uses_normalized_time_and_keeps_generation_local(client, tmp_db, tmp_path):
    session = _session("sparse", [
        ("2026-11-01T05:32:00+05:30", "user_message", "user", "Review the small prototype."),
        ("2026-11-01T00:02:00Z", "user_message", "user", "Check whether the imported sample opens."),
    ])
    exported = build_pka_export(tmp_path, sessions_spec=[session])
    imported = import_pka_export(tmp_db, exported)
    assert imported.status == "SUCCESS"
    base = "/api/projects/demo-proj/series"
    result = client.post(f"{base}/suggest-outline?include_review=true").json()
    assert len(result["outline"]["episodes"]) == 1
    assert result["outline"]["episodes"][0]["evidence_ids"] == ["sparse:L1", "sparse:L2"]
    assert [c["timestamp"] for c in result["review"]["claims"]] == ["2026-11-01T00:02:00+00:00"] * 2
    assert result["review"]["claims"][0]["source_timestamp"] == "2026-11-01T05:32:00+05:30"
    assert client.post(base, json=result["outline"]).status_code == 201


def test_date_scope_recovers_late_history_and_checkpoint_matches_truncated_outline(client, tmp_db, tmp_path):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    records = [
        ((start + timedelta(days=i)).isoformat(), "user_message", "user", f"Review checkpoint {i}.")
        for i in range(102)
    ]
    records.append((None, "user_message", "user", "Investigate the undated notes."))
    session = _session("long-history", records)
    assert import_pka_export(tmp_db, build_pka_export(tmp_path, sessions_spec=[session])).status == "SUCCESS"
    base = "/api/projects/demo-proj/series/suggest-outline?include_review=true"
    unfiltered = client.post(base).json()
    assert unfiltered["outline"]["checkpoint"] == (start + timedelta(days=99)).isoformat()
    assert unfiltered["review"]["scope"]["omitted_episodes"] == 2
    date_from = (start + timedelta(days=100)).date().isoformat()
    through = (start + timedelta(days=101)).date().isoformat()
    scoped = client.post(f"{base}&from_date={date_from}&through_date={through}").json()
    assert [episode["evidence_ids"] for episode in scoped["outline"]["episodes"]] == [
        ["long-history:L101"], ["long-history:L102"],
    ]
    assert scoped["outline"]["checkpoint"] == (start + timedelta(days=101)).isoformat()
    assert scoped["review"]["scope"]["excluded_undated_events"] == 1
    assert scoped["review"]["scope"]["omitted_episodes"] == 0
    assert client.post(f"{base}&from_date={through}&through_date={date_from}").status_code == 422
    empty = client.post(f"{base}&from_date=2026-12-01").json()
    assert empty["outline"]["episodes"] == [] and empty["outline"]["checkpoint"] is None

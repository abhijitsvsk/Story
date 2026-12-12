"""Reconstruct a reviewable narrative from classified project evidence."""

import json
import re
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path

from story.analysis import compute_project_fingerprint, run_project_analysis
from story.canonical import StoryConflict, StoryInputError, StoryNotFound, _prompt_text
from story.classifier import _extract_text
from story.db import db_session
from story.episodes import DEFAULT_GAP_THRESHOLD_SECONDS, _parse_iso_ts


_OBSERVATIONS = {"TOOL_RESULT", "TEST_RESULT", "ERROR"}
_ATTEMPTS = {"TOOL_CALL", "TEST_EXECUTION", "FILE_OPERATION", "VERIFICATION", "SUBAGENT_ACTIVITY"}
_FAILED_TEST = re.compile(r"\b[1-9]\d*\s+(?:failed|errors?)\b|^\s*tests? failed[.!]?\s*$", re.I | re.M)
_PASSED_TEST = re.compile(r"\b[1-9]\d*\s+passed\b|^\s*(?:tests? passed|all tests pass(?:ed)?)[.!]?\s*$", re.I | re.M)
_RESULT_STAGES = {"test": "TESTED", "verification": "VERIFIED", "implementation": "IMPLEMENTED",
                  "deployment": "DEPLOYED", "release": "RELEASED"}
_LATEST = datetime.max.replace(tzinfo=timezone.utc)


def _status(row, content, text):
    category = row["category"]
    if row["evidence_type"] == "tool_result":
        if isinstance(content, dict):
            kind, outcome = content.get("kind"), content.get("outcome")
            if isinstance(kind, str) and kind in _RESULT_STAGES and outcome in ("passed", "failed", "succeeded"):
                stage = _RESULT_STAGES[kind]
                if kind in ("deployment", "release") and not (
                    isinstance(content.get("receipt_id"), str) and content["receipt_id"].strip()
                ):
                    return "ATTEMPTED", None
                if outcome == "failed" and kind in ("implementation", "deployment", "release"):
                    stage = "ATTEMPTED"
                return stage, outcome
        if category == "TEST_RESULT" or _FAILED_TEST.search(text) or _PASSED_TEST.search(text):
            outcome = "failed" if _FAILED_TEST.search(text) else "passed" if _PASSED_TEST.search(text) else None
            return "TESTED", outcome
        return "ATTEMPTED", "failed" if category == "ERROR" else None
    if category in ("USER_DECISION", "ASSISTANT_PLAN"):
        return "PLANNED", None
    if category in _ATTEMPTS or category == "ERROR":
        return "ATTEMPTED", "failed" if category == "ERROR" else None
    return "DISCUSSED", None


def _chronology(rows):
    events = []
    for row in rows:
        event = dict(row)
        parsed = _parse_iso_ts(row["timestamp"])
        event["instant"] = parsed.astimezone(timezone.utc) if parsed else None
        events.append(event)
    return sorted(events, key=lambda e: (e["instant"] is None, e["instant"] or _LATEST,
                                        e["conversation_id"], e["sequence_number"], e["source_event_id"]))


def _review_events(events, artifact_paths):
    claims, reports, issues = {}, {}, []
    pending = {}
    for event in sorted(events, key=lambda e: (e["conversation_id"], e["sequence_number"], e["source_event_id"])):
        category, conversation, event_id = event["category"], event["conversation_id"], event["source_event_id"]
        if category == "SYSTEM_CONTEXT":
            continue
        content = None if event["has_thinking"] else json.loads(event["content_json"])
        text = _extract_text(content)
        stage, outcome = _status(event, content, text)
        references = json.loads(event["attachment_references_json"])
        artifacts = [path for path in references if isinstance(path, str) and (conversation, path) in artifact_paths]
        if len(artifacts) < len(references):
            issues.append({"event_id": event_id, "reason": "Some artifact references are missing from the session export."})
        claim = {
            "category": category, "stage": stage, "outcome": outcome,
            "support": "ambiguous" if event["is_ambiguous"] else "reported" if event["is_claim_only"] else "recorded",
            "evidence_ids": [event_id], "conversation_id": conversation,
            "parent_conversation_id": event["parent_conversation_id"], "sequence_number": event["sequence_number"],
            "timestamp": event["instant"].isoformat() if event["instant"] else None,
            "source_timestamp": event["timestamp"], "source_reference": event["source_reference"],
            "excerpt": _prompt_text(text, 280), "artifact_paths": artifacts, "related_attempt_id": None,
            "attempt_link_confidence": None,
        }
        if category in _ATTEMPTS:
            pending[conversation] = event if len(json.loads(event["tool_calls_json"])) == 1 else None
        elif category in _OBSERVATIONS:
            previous = pending.pop(conversation, None)
            if previous and event["sequence_number"] == previous["sequence_number"] + 1 and (
                stage != "TESTED" or previous["category"] == "TEST_EXECUTION"
            ) and (
                event["instant"] is None or previous["instant"] is None or previous["instant"] <= event["instant"]
            ):
                claim["related_attempt_id"] = previous["source_event_id"]
                claim["attempt_link_confidence"] = "inferred"
            else:
                issues.append({"event_id": event_id, "reason": "No unique adjacent attempt for the recorded result."})
        else:
            pending.pop(conversation, None)
        if category == "ASSISTANT_CLAIM" and text.strip():
            # Preserve the sources, but don't count a verbatim report as independent corroboration.
            identity = " ".join(text.split())
            reports.setdefault(identity, []).append(event_id)
        claims[event_id] = claim

    ordering = {event["source_event_id"]: i for i, event in enumerate(events)}
    duplicates = set()
    for event_ids in reports.values():
        if len({claims[event_id]["conversation_id"] for event_id in event_ids}) > 1:
            first, *rest = sorted(event_ids, key=ordering.get)
            claims[first]["evidence_ids"].extend(rest)
            duplicates.update(rest)
    return claims, duplicates, issues


def _groups(events, issues):
    groups = []
    latest = {}
    for event in events:
        if event["is_ambiguous"] or event["is_claim_only"] or event["category"] in {"UNKNOWN", "SYSTEM_CONTEXT"}:
            continue
        conversation = event["conversation_id"]
        group = latest.get(conversation)
        own_block = group and (conversation, event["episode_id"]) in group["blocks"]
        turning_point = group and event["category"] == "USER_DECISION" and group["observed"]
        if not own_block or turning_point:
            parent = latest.get(event["parent_conversation_id"]) if event["is_subagent"] else None
            anchor = next((e for e in reversed(parent["events"])
                           if e["conversation_id"] == event["parent_conversation_id"]), None) if parent else None
            nearby_parent = (
                anchor and event["instant"] and anchor["instant"] and not turning_point
                and 0 <= (event["instant"] - anchor["instant"]).total_seconds() <= DEFAULT_GAP_THRESHOLD_SECONDS
                and parent is groups[-1]
            )
            if nearby_parent:
                group = parent
            else:
                group = {"events": [], "blocks": set(), "observed": False,
                         "reason": "decision_after_result" if turning_point else "development_block"}
                groups.append(group)
                if event["is_subagent"]:
                    issues.append({"event_id": event["source_event_id"],
                                   "reason": "Parent relationship is recorded, but this activity has no nearby parent turn."})
        latest[conversation] = group
        group["events"].append(event)
        group["blocks"].add((conversation, event["episode_id"]))
        group["observed"] |= event["category"] in _OBSERVATIONS
    return groups


def _episode(group, claims, opening):
    members = group["events"]
    observations = [e for e in members if e["category"] in _OBSERVATIONS]
    ordinary = [e for e in members if e["category"] not in _OBSERVATIONS]
    selected = observations[:8] + ordinary[:16 - min(len(observations), 8)]
    # Keep attempts for the selected outcomes when available within the same group.
    by_id = {e["source_event_id"]: e for e in members}
    chosen = {e["source_event_id"] for e in selected}
    protected = {claims[e["source_event_id"]]["related_attempt_id"] for e in observations[:8]}
    for event in observations[:8]:
        related = claims[event["source_event_id"]]["related_attempt_id"]
        if related in by_id and related not in chosen:
            if len(chosen) == 16:
                replace = next((e["source_event_id"] for e in reversed(ordinary)
                                if e["source_event_id"] in chosen and e["source_event_id"] not in protected), None)
                if replace is None:
                    continue
                chosen.remove(replace)
            chosen.add(related)
    first = members[0]
    title = _prompt_text(first["title"], 160)
    subject = f" in {title}" if title else ""
    if group["reason"] == "decision_after_result":
        goal = f"Explain the decision{subject} that followed the recorded result."
    elif observations:
        goal = f"Describe the recorded work and its observed result{subject}."
    else:
        goal = f"Explain the recorded {first['episode_type'].lower()} activity{subject} and where the evidence ends."
    if opening:
        goal = f"Introduce the project and its documented problem. {goal}"
    return {
        "key": f"turn-{sha256(first['source_event_id'].encode()).hexdigest()[:16]}",
        "purpose": goal,
        "evidence_ids": [e["source_event_id"] for e in members if e["source_event_id"] in chosen],
    }


def suggest_outline(
    db_path: Path, project_id: str, *, include_review: bool = False,
    from_date: date | None = None, through_date: date | None = None,
) -> dict:
    if from_date and through_date and from_date > through_date:
        raise StoryInputError("The start date must be on or before the end date.")
    scoped = from_date is not None or through_date is not None
    with db_session(db_path) as conn:
        if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone() is None:
            raise StoryNotFound("Project not found.")
    result = run_project_analysis(db_path, project_id)
    if result.status == "FAILED":
        raise StoryConflict("Analysis must succeed before Story can propose an outline.")
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN")
        if compute_project_fingerprint(conn, project_id) != result.input_fingerprint:
            raise StoryConflict("Project source changed during outline preparation. Try again.")
        project = conn.execute(
            "SELECT project_name, latest_manifest_hash, latest_exported_at FROM projects WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        rows = conn.execute(
            """
            SELECT e.episode_id, e.episode_type, e.title, w.source_event_id, w.category,
                   w.timestamp, w.is_ambiguous, w.is_claim_only, w.evidence_type, w.conversation_id,
                   w.parent_conversation_id, w.is_subagent, w.sequence_number, s.content_json,
                   s.tool_calls_json, s.has_thinking, s.source_reference, s.attachment_references_json
            FROM development_episodes e
            JOIN work_events w ON w.episode_id = e.episode_id AND w.project_id = e.project_id
            JOIN conversation_events s ON s.event_id = w.source_event_id AND s.project_id = w.project_id
            WHERE e.project_id = ? AND e.run_id = ?
            """,
            (project_id, result.run_id),
        ).fetchall()
        artifacts = {tuple(row) for row in conn.execute(
            "SELECT conversation_id, rel_path FROM session_artifacts WHERE project_id = ?", (project_id,),
        )}
    events = _chronology(rows)
    excluded_undated = 0
    if scoped:
        excluded_undated = sum(event["instant"] is None for event in events)
        events = [
            event for event in events if event["instant"] is not None
            and (from_date is None or event["instant"].date() >= from_date)
            and (through_date is None or event["instant"].date() <= through_date)
        ]
    claims, duplicates, issues = _review_events(events, artifacts)
    groups = _groups(events, issues)
    episodes = [_episode(group, claims, i == 0) for i, group in enumerate(groups[:100])]
    selected = {event_id for episode in episodes for event_id in episode["evidence_ids"]}
    evidence = [event for event in events if event["source_event_id"] in selected]
    checkpoint = max((event["instant"] for event in evidence if event["instant"]), default=None)
    uncertain = len(events) - sum(len(group["events"]) for group in groups)

    gaps = []
    if uncertain:
        gaps.append(f"{uncertain} ambiguous, claim-only or context events need separate review.")
    if checkpoint is None and not scoped:
        gaps.append("The selected events lack a reliable date. The export date is provisional.")
        checkpoint = _parse_iso_ts(project["latest_exported_at"])
    undated = sum(event["instant"] is None for event in evidence)
    if undated:
        gaps.append(f"{undated} outline evidence events have no reliable timestamp. Their chronological position is provisional.")
    if issues:
        gaps.append(f"{len(issues)} activity links need review before using them to explain cause and effect.")
    if excluded_undated:
        gaps.append(f"The UTC date range omits {excluded_undated} undated events. Review them in the unfiltered history.")
    if len(groups) > 100:
        gaps.append(f"This proposal includes the first 100 narrative units and leaves out {len(groups) - 100} later units. "
                    "Use a narrower UTC date range to review that work.")
    if not groups:
        gaps.append("No evidence-ready episode was found. Inspect the source before creating an outline.")
    outline = {
        "manifest_sha256": project["latest_manifest_hash"],
        "objective": f"Explain the evidenced development journey of {project['project_name']}.",
        "checkpoint": checkpoint.isoformat() if checkpoint else None,
        "episodes": episodes,
        "gaps": gaps,
    }
    if not include_review:
        return outline
    return {"outline": outline, "review": {
        "completion": "review_required" if any(c["stage"] == "RELEASED" for c in claims.values()) else "unconfirmed",
        "claims": [claims[e["source_event_id"]] for e in events
                   if e["source_event_id"] in claims and e["source_event_id"] not in duplicates],
        "unresolved_links": issues,
        "scope": {
            "from_date": from_date.isoformat() if from_date else None,
            "through_date": through_date.isoformat() if through_date else None,
            "excluded_undated_events": excluded_undated, "omitted_episodes": max(0, len(groups) - 100),
        },
    }}

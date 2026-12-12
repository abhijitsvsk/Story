"""Deterministic, evidence-backed story candidate discovery engine."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

from story.classifier import ALGORITHM_VERSION, ClassifiedWorkEvent
from story.episodes import DevelopmentEpisode

CANDIDATE_TYPES = (
    "PROJECT_START",
    "PROBLEM_AND_RESOLUTION",
    "TECHNICAL_DECISION",
    "FEATURE_IMPLEMENTATION",
    "DEBUGGING_JOURNEY",
    "TESTING_AND_VERIFICATION",
    "ARCHITECTURE_CHANGE",
    "INTEGRATION",
    "DEPLOYMENT",
    "LESSON_LEARNED",
    "DEVELOPMENT_MILESTONE",
)

CLAIM_STATUSES = ("SUPPORTED", "NEEDS_REVIEW", "INFERRED", "UNRESOLVED")


@dataclass(frozen=True)
class CandidateEvidenceRef:
    source_event_id: str
    work_event_id: str
    episode_id: str
    conversation_id: str
    evidence_type: str
    claim_text: str
    support_role: str
    source_reference: str
    is_verified: bool = False


@dataclass(frozen=True)
class DiscoveredCandidate:
    candidate_id: str
    project_id: str
    candidate_type: str
    title: str
    summary: str
    start_timestamp: str | None
    end_timestamp: str | None
    conversation_ids: tuple[str, ...]
    episode_ids: tuple[str, ...]
    evidence_references: tuple[CandidateEvidenceRef, ...]
    claim_status: str
    confidence: str
    review_status: str
    unresolved_questions: tuple[str, ...]
    analysis_version: str


def _deterministic_candidate_id(
    algorithm_version: str,
    project_id: str,
    candidate_type: str,
    episode_ids: Sequence[str],
) -> str:
    raw = f"{algorithm_version}:{project_id}:{candidate_type}:{','.join(episode_ids)}"
    return f"cand-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _pick_evidence_for_episode(
    ep: DevelopmentEpisode,
    events_by_id: dict[str, ClassifiedWorkEvent],
    source_refs: dict[str, str],
    *,
    preferred_categories: set[str] | None = None,
    limit: int = 4,
) -> list[CandidateEvidenceRef]:
    refs: list[CandidateEvidenceRef] = []
    seen_events: set[str] = set()

    # First pass: preferred categories
    for we_id in ep.work_event_ids:
        if len(refs) >= limit:
            break
        we = events_by_id.get(we_id)
        if we is None or we.source_event_id in seen_events:
            continue
        if preferred_categories and we.category not in preferred_categories:
            continue
        seen_events.add(we.source_event_id)
        role = _support_role_for_category(we.category)
        refs.append(
            CandidateEvidenceRef(
                source_event_id=we.source_event_id,
                work_event_id=we.work_event_id,
                episode_id=ep.episode_id,
                conversation_id=we.conversation_id,
                evidence_type=we.evidence_type,
                claim_text=we.text_preview or f"{we.category} ({we.original_type})",
                support_role=role,
                source_reference=source_refs.get(we.source_event_id, we.source_event_id),
                is_verified=False,
            )
        )

    # Second pass: fallback to any non-SYSTEM_CONTEXT event if needed
    if not refs:
        for we_id in ep.work_event_ids:
            if len(refs) >= limit:
                break
            we = events_by_id.get(we_id)
            if we is None or we.source_event_id in seen_events:
                continue
            seen_events.add(we.source_event_id)
            refs.append(
                CandidateEvidenceRef(
                    source_event_id=we.source_event_id,
                    work_event_id=we.work_event_id,
                    episode_id=ep.episode_id,
                    conversation_id=we.conversation_id,
                    evidence_type=we.evidence_type,
                    claim_text=we.text_preview or f"{we.category} ({we.original_type})",
                    support_role=_support_role_for_category(we.category),
                    source_reference=source_refs.get(we.source_event_id, we.source_event_id),
                    is_verified=False,
                )
            )
    return refs


def _support_role_for_category(category: str) -> str:
    if category in {"USER_REQUIREMENT", "USER_DECISION"}:
        return "trigger"
    if category in {"ASSISTANT_PLAN", "ASSISTANT_CLAIM"}:
        return "claim"
    if category in {"TOOL_CALL", "FILE_OPERATION", "TEST_EXECUTION", "VERIFICATION", "SUBAGENT_ACTIVITY"}:
        return "attempt"
    if category in {"TOOL_RESULT", "TEST_RESULT"}:
        return "outcome"
    if category == "ERROR":
        return "error_signal"
    return "context"


def discover_story_candidates(
    project_id: str,
    episodes: Sequence[DevelopmentEpisode],
    work_events: Sequence[ClassifiedWorkEvent],
    *,
    source_references: dict[str, str] | None = None,
    conversation_titles: dict[str, str] | None = None,
    algorithm_version: str = ALGORITHM_VERSION,
) -> list[DiscoveredCandidate]:
    """Discover restrained, evidence-backed story candidates from episodes."""
    if not episodes:
        return []

    source_refs = source_references or {}
    titles = conversation_titles or {}
    events_by_id = {e.work_event_id: e for e in work_events}

    sorted_eps = sorted(
        episodes,
        key=lambda ep: (
            0 if ep.timestamp_known else 1,
            ep.start_timestamp or "",
            1 if ep.is_subagent else 0,
            ep.conversation_id,
            ep.first_sequence_number,
        ),
    )

    candidates: list[DiscoveredCandidate] = []
    used_keys: set[tuple[str, tuple[str, ...]]] = set()
    emitted_evidence_by_eps: dict[tuple[str, ...], list[set[str]]] = {}

    def _add_candidate(
        candidate_type: str,
        title: str,
        summary: str,
        eps: Sequence[DevelopmentEpisode],
        evidence: Sequence[CandidateEvidenceRef],
        claim_status: str,
        confidence: str,
        unresolved_questions: Sequence[str] = (),
    ) -> None:
        if not evidence:
            return
        ep_ids = tuple(ep.episode_id for ep in eps)
        key = (candidate_type, ep_ids)
        if key in used_keys:
            return

        ev_event_ids = {ref.source_event_id for ref in evidence}
        if candidate_type != "PROJECT_START":
            for prev_ids in emitted_evidence_by_eps.get(ep_ids, ()):
                if not prev_ids or not ev_event_ids:
                    continue
                overlap = len(ev_event_ids & prev_ids) / min(len(ev_event_ids), len(prev_ids))
                if overlap >= 0.5:
                    return

        used_keys.add(key)
        if candidate_type != "PROJECT_START":
            emitted_evidence_by_eps.setdefault(ep_ids, []).append(ev_event_ids)

        conv_ids = tuple(dict.fromkeys(ep.conversation_id for ep in eps))
        known_starts = [ep.start_timestamp for ep in eps if ep.timestamp_known and ep.start_timestamp]
        known_ends = [ep.end_timestamp for ep in eps if ep.timestamp_known and ep.end_timestamp]
        start_ts = min(known_starts) if known_starts else None
        end_ts = max(known_ends) if known_ends else None

        candidates.append(
            DiscoveredCandidate(
                candidate_id=_deterministic_candidate_id(algorithm_version, project_id, candidate_type, ep_ids),
                project_id=project_id,
                candidate_type=candidate_type,
                title=title,
                summary=summary,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                conversation_ids=conv_ids,
                episode_ids=ep_ids,
                evidence_references=tuple(evidence),
                claim_status=claim_status,
                confidence=confidence,
                review_status="pending_review",
                unresolved_questions=tuple(unresolved_questions),
                analysis_version=algorithm_version,
            )
        )

    # 1. PROJECT_START from earliest parent episode
    parent_eps = [ep for ep in sorted_eps if not ep.is_subagent]
    first_parent = parent_eps[0] if parent_eps else sorted_eps[0]
    ev_start = _pick_evidence_for_episode(
        first_parent,
        events_by_id,
        source_refs,
        preferred_categories={"USER_REQUIREMENT", "ASSISTANT_PLAN", "FILE_OPERATION"},
    )
    conv_label = titles.get(first_parent.conversation_id) or first_parent.conversation_id[:8]
    _add_candidate(
        "PROJECT_START",
        f"Project activity started: {conv_label}",
        (
            f"Earliest recorded episode in conversation '{conv_label}' "
            f"({first_parent.event_count} events, sequences #{first_parent.first_sequence_number}-#{first_parent.last_sequence_number})."
        ),
        [first_parent],
        ev_start,
        "SUPPORTED" if first_parent.category_counts.get("USER_REQUIREMENT", 0) > 0 else "NEEDS_REVIEW",
        "high" if first_parent.timestamp_known else "medium",
        unresolved_questions=(
            () if first_parent.timestamp_known else ("Episode timestamp is missing; chronology relies on sequence numbers.",)
        ),
    )

    # Group episodes by conversation for sequential pattern matching
    by_conv: dict[str, list[DevelopmentEpisode]] = {}
    for ep in sorted_eps:
        by_conv.setdefault(ep.conversation_id, []).append(ep)

    for conv_id, conv_eps in by_conv.items():
        conv_eps_sorted = sorted(conv_eps, key=lambda e: e.first_sequence_number)
        c_title = titles.get(conv_id) or conv_id[:8]

        for idx, ep in enumerate(conv_eps_sorted):
            counts = ep.category_counts

            # 2. TECHNICAL_DECISION / ARCHITECTURE_CHANGE
            if ep.episode_type == "Architecture decisions" or counts.get("USER_DECISION", 0) > 0:
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"USER_DECISION", "USER_REQUIREMENT", "ASSISTANT_PLAN"},
                )
                has_user_decision = counts.get("USER_DECISION", 0) > 0
                _add_candidate(
                    "TECHNICAL_DECISION" if has_user_decision else "ARCHITECTURE_CHANGE",
                    f"Decision recorded in {c_title} (#{ep.first_sequence_number}-#{ep.last_sequence_number})",
                    (
                        f"Episode contains {counts.get('USER_DECISION', 0)} user decision(s) and "
                        f"{counts.get('ASSISTANT_PLAN', 0)} assistant plan statement(s) across {ep.event_count} events."
                    ),
                    [ep],
                    ev,
                    "SUPPORTED" if has_user_decision else "NEEDS_REVIEW",
                    "high" if has_user_decision else "medium",
                )

            # 3. PROBLEM_AND_RESOLUTION / DEBUGGING_JOURNEY
            if counts.get("ERROR", 0) > 0 or ep.episode_type == "Debugging":
                # Check if same or next episode has a test/verification/claim follow-up
                next_ep = conv_eps_sorted[idx + 1] if idx + 1 < len(conv_eps_sorted) else None
                follow_up_in_same = (
                    counts.get("TEST_EXECUTION", 0) > 0
                    or counts.get("VERIFICATION", 0) > 0
                    or counts.get("ASSISTANT_CLAIM", 0) > 0
                )
                follow_up_in_next = next_ep is not None and (
                    next_ep.category_counts.get("TEST_EXECUTION", 0) > 0
                    or next_ep.category_counts.get("VERIFICATION", 0) > 0
                    or next_ep.category_counts.get("ASSISTANT_CLAIM", 0) > 0
                )
                eps_group = [ep, next_ep] if (not follow_up_in_same and follow_up_in_next and next_ep) else [ep]
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"ERROR", "TEST_EXECUTION", "VERIFICATION", "FILE_OPERATION", "ASSISTANT_CLAIM"},
                    limit=4,
                )
                if len(eps_group) > 1 and next_ep is not None:
                    ev.extend(
                        _pick_evidence_for_episode(
                            next_ep,
                            events_by_id,
                            source_refs,
                            preferred_categories={"TEST_EXECUTION", "VERIFICATION", "ASSISTANT_CLAIM"},
                            limit=2,
                        )
                    )

                if follow_up_in_same or follow_up_in_next:
                    _add_candidate(
                        "PROBLEM_AND_RESOLUTION",
                        f"Error and follow-up activity in {c_title}",
                        (
                            f"Recorded {counts.get('ERROR', 0)} error event(s) followed by "
                            f"subsequent tool/test or assistant claim activity. Resolution is inferred and requires review."
                        ),
                        eps_group,
                        ev,
                        "INFERRED",
                        "medium",
                        unresolved_questions=(
                            "Error was followed by subsequent activity, but resolution is not independently verified.",
                        ),
                    )
                else:
                    _add_candidate(
                        "DEBUGGING_JOURNEY",
                        f"Error recorded without verified resolution in {c_title}",
                        (
                            f"Recorded {counts.get('ERROR', 0)} error event(s) across {ep.event_count} events "
                            f"with no verified resolution in the episode."
                        ),
                        [ep],
                        ev,
                        "UNRESOLVED",
                        "medium",
                        unresolved_questions=("No verified test pass or resolution record follows the recorded error.",),
                    )

            # 4. TESTING_AND_VERIFICATION (require >= 2 test/verification events or execution + result)
            test_exec_cnt = counts.get("TEST_EXECUTION", 0)
            test_res_cnt = counts.get("TEST_RESULT", 0)
            verify_cnt = counts.get("VERIFICATION", 0)
            has_substantive_testing = (test_exec_cnt > 0 and test_res_cnt > 0) or (
                test_exec_cnt + test_res_cnt + verify_cnt >= 2
            )
            if has_substantive_testing and (
                ep.episode_type in {"Testing", "Verification"} or test_exec_cnt + test_res_cnt + verify_cnt >= 2
            ):
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"TEST_EXECUTION", "TEST_RESULT", "VERIFICATION", "ASSISTANT_CLAIM"},
                )
                _add_candidate(
                    "TESTING_AND_VERIFICATION",
                    f"Testing / verification activity in {c_title}",
                    (
                        f"Recorded {test_exec_cnt} test execution call(s), "
                        f"{test_res_cnt} test result(s), and "
                        f"{verify_cnt} verification command(s)."
                    ),
                    [ep],
                    ev,
                    "NEEDS_REVIEW",
                    "medium",
                    unresolved_questions=(
                        "Transcript test commands and outputs are not independently verified execution records.",
                    ),
                )

            # 5. INTEGRATION (require substantive subagent delegation/tool activity, not system notifications alone)
            ep_events = [events_by_id[we_id] for we_id in ep.work_event_ids if we_id in events_by_id]
            subagent_tool_calls = [
                e for e in ep_events if e.category == "SUBAGENT_ACTIVITY" and e.evidence_type == "tool_call"
            ]
            has_substantive_work = any(
                e.category in {"FILE_OPERATION", "TOOL_CALL", "TEST_EXECUTION"} for e in ep_events
            )
            if subagent_tool_calls or (ep.episode_type == "Integration" and has_substantive_work):
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"SUBAGENT_ACTIVITY", "USER_REQUIREMENT", "ASSISTANT_CLAIM"},
                )
                _add_candidate(
                    "INTEGRATION",
                    f"Subagent coordination in {c_title}",
                    (
                        f"Recorded {len(subagent_tool_calls)} subagent delegation call(s) and "
                        f"{counts.get('SUBAGENT_ACTIVITY', 0)} total subagent activity event(s) across {ep.event_count} events."
                    ),
                    [ep],
                    ev,
                    "SUPPORTED" if (subagent_tool_calls and not ep.is_subagent) else "NEEDS_REVIEW",
                    "medium",
                )

            # 6. FEATURE_IMPLEMENTATION (substantive implementation episode)
            if ep.episode_type == "Implementation" and ep.event_count >= 10:
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"USER_REQUIREMENT", "FILE_OPERATION", "TOOL_CALL", "ASSISTANT_CLAIM"},
                )
                file_ops = counts.get("FILE_OPERATION", 0)
                tool_calls = counts.get("TOOL_CALL", 0)
                claims = counts.get("ASSISTANT_CLAIM", 0)
                _add_candidate(
                    "FEATURE_IMPLEMENTATION",
                    f"Implementation work in {c_title} (#{ep.first_sequence_number}-#{ep.last_sequence_number})",
                    (
                        f"Recorded {ep.event_count} events including {file_ops} file operation(s), "
                        f"{tool_calls} other tool call(s), and {claims} assistant claim(s) (unverified)."
                    ),
                    [ep],
                    ev,
                    "NEEDS_REVIEW" if claims > 0 else "SUPPORTED",
                    "high" if (file_ops + tool_calls) > 0 else "medium",
                    unresolved_questions=(
                        ("Assistant implementation claims require independent verification against code/tests.",)
                        if claims > 0
                        else ()
                    ),
                )

            # 7. DEPLOYMENT
            if ep.episode_type == "Deployment":
                ev = _pick_evidence_for_episode(
                    ep,
                    events_by_id,
                    source_refs,
                    preferred_categories={"TOOL_CALL", "VERIFICATION", "ASSISTANT_CLAIM"},
                )
                _add_candidate(
                    "DEPLOYMENT",
                    f"Deployment-related activity in {c_title}",
                    f"Episode of {ep.event_count} events referencing deployment or server execution.",
                    [ep],
                    ev,
                    "NEEDS_REVIEW",
                    "medium",
                )

    return candidates

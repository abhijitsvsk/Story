"""Deterministic development episode reconstruction engine for Story."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from story.classifier import ALGORITHM_VERSION, ClassifiedWorkEvent

DEFAULT_GAP_THRESHOLD_SECONDS = 1800  # 30 minutes

EPISODE_TYPES = (
    "Initial planning",
    "Requirement clarification",
    "Architecture decisions",
    "Implementation",
    "Debugging",
    "Testing",
    "Integration",
    "Verification",
    "Deployment",
    "Documentation",
    "Unclassified development activity",
)


@dataclass(frozen=True)
class DevelopmentEpisode:
    episode_id: str
    project_id: str
    conversation_id: str
    parent_conversation_id: str | None
    is_subagent: bool
    episode_type: str
    title: str
    start_timestamp: str | None
    end_timestamp: str | None
    timestamp_known: bool
    first_sequence_number: int
    last_sequence_number: int
    event_count: int
    source_event_ids: tuple[str, ...]
    work_event_ids: tuple[str, ...]
    segmentation_reason: str
    classification_confidence: str
    category_counts: dict[str, int]


def _parse_iso_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        cleaned = value.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _deterministic_episode_id(
    algorithm_version: str,
    project_id: str,
    conversation_id: str,
    first_seq: int,
    last_seq: int,
) -> str:
    raw = f"{algorithm_version}:{project_id}:{conversation_id}:{first_seq}:{last_seq}"
    return f"ep-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _classify_episode_type(
    events: Sequence[ClassifiedWorkEvent],
    *,
    is_first_in_conversation: bool,
) -> tuple[str, str]:
    counts = Counter(e.category for e in events)
    total = len(events)
    ambiguous_or_unknown = sum(1 for e in events if e.category in {"UNKNOWN", "SYSTEM_CONTEXT"})
    combined_text = " ".join(e.text_preview.lower() for e in events[:12])

    if total > 0 and ambiguous_or_unknown == total:
        return "Unclassified development activity", "low"

    if counts["ERROR"] >= 2 or (
        counts["ERROR"] >= 1 and (counts["FILE_OPERATION"] > 0 or counts["TEST_EXECUTION"] > 0)
    ):
        return "Debugging", "high"

    if counts["TEST_EXECUTION"] > 0 or counts["TEST_RESULT"] > 0:
        return "Testing", "high"

    if counts["VERIFICATION"] > 0:
        return "Verification", "high"

    if counts["USER_DECISION"] > 0 or "architecture" in combined_text or "decision" in combined_text:
        return "Architecture decisions", "medium"

    if is_first_in_conversation and counts["USER_REQUIREMENT"] > 0 and (
        counts["ASSISTANT_PLAN"] > 0 or counts["FILE_OPERATION"] <= 3
    ):
        return "Initial planning", "high"

    if counts["USER_REQUIREMENT"] > 0 and counts["TOOL_CALL"] == 0 and counts["FILE_OPERATION"] == 0:
        return "Requirement clarification", "medium"

    if counts["SUBAGENT_ACTIVITY"] > 0 and counts["SUBAGENT_ACTIVITY"] >= counts["FILE_OPERATION"]:
        return "Integration", "medium"

    if any(kw in combined_text for kw in ("deploy", "release", "uvicorn", "docker")):
        return "Deployment", "medium"

    if counts["FILE_OPERATION"] > 0 and any(kw in combined_text for kw in (".md", "readme", "documentation", "report")):
        if counts["TOOL_CALL"] == 0 and counts["TEST_EXECUTION"] == 0:
            return "Documentation", "medium"

    if counts["FILE_OPERATION"] > 0 or counts["TOOL_CALL"] > 0 or counts["ASSISTANT_CLAIM"] > 0:
        return "Implementation", "high" if (counts["FILE_OPERATION"] + counts["TOOL_CALL"]) > 0 else "medium"

    if counts["ASSISTANT_PLAN"] > 0:
        return "Initial planning", "medium"

    return "Unclassified development activity", "low"


def _build_episode_title(episode_type: str, conv_title: str, events: Sequence[ClassifiedWorkEvent]) -> str:
    label = conv_title.strip() if conv_title and conv_title.strip() else events[0].conversation_id[:8]
    first_seq = events[0].sequence_number
    last_seq = events[-1].sequence_number
    return f"{episode_type}: {label} (#{first_seq}-#{last_seq})"


def reconstruct_episodes(
    work_events: Sequence[ClassifiedWorkEvent],
    *,
    conversation_titles: dict[str, str] | None = None,
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS,
    algorithm_version: str = ALGORITHM_VERSION,
) -> list[DevelopmentEpisode]:
    """Group classified work events into deterministic development episodes.

    Conversation boundaries are hard boundaries. Events within each conversation
    are ordered by sequence_number.
    """
    titles = conversation_titles or {}
    by_conv: dict[str, list[ClassifiedWorkEvent]] = {}
    for ev in work_events:
        by_conv.setdefault(ev.conversation_id, []).append(ev)

    episodes: list[DevelopmentEpisode] = []

    for conv_id in sorted(by_conv.keys()):
        conv_events = sorted(by_conv[conv_id], key=lambda e: e.sequence_number)
        if not conv_events:
            continue

        chunks: list[tuple[list[ClassifiedWorkEvent], str]] = []
        current: list[ClassifiedWorkEvent] = []
        current_reason = "conversation_start"

        for ev in conv_events:
            if not current:
                current.append(ev)
                continue

            prev = current[-1]
            prev_ts = _parse_iso_ts(prev.timestamp)
            curr_ts = _parse_iso_ts(ev.timestamp)

            split_reason: str | None = None
            if prev_ts is not None and curr_ts is not None:
                gap = (curr_ts - prev_ts).total_seconds()
                if gap > gap_threshold_seconds:
                    split_reason = f"time_gap_exceeded (>{gap_threshold_seconds}s)"

            if split_reason is None and len(current) >= 5:
                has_work = any(
                    e.category not in {"USER_REQUIREMENT", "USER_DECISION", "SYSTEM_CONTEXT"}
                    for e in current
                )
                if has_work and ev.category in {"USER_REQUIREMENT", "USER_DECISION"}:
                    split_reason = "new_user_turn_after_work_block"
                elif ev.original_type == "CHECKPOINT":
                    split_reason = "context_checkpoint_boundary"

            if split_reason is not None:
                chunks.append((current, current_reason))
                current = [ev]
                current_reason = split_reason
            else:
                current.append(ev)

        if current:
            chunks.append((current, current_reason))

        for idx, (chunk, seg_reason) in enumerate(chunks):
            first_seq = chunk[0].sequence_number
            last_seq = chunk[-1].sequence_number
            known_ts_pairs = [
                (_parse_iso_ts(e.timestamp), e.timestamp)
                for e in chunk
                if e.timestamp_known and e.timestamp
            ]
            parsed_pairs = [(dt, raw) for dt, raw in known_ts_pairs if dt is not None]
            ts_known = bool(known_ts_pairs)
            if parsed_pairs:
                start_ts = min(parsed_pairs, key=lambda p: p[0])[1]
                end_ts = max(parsed_pairs, key=lambda p: p[0])[1]
            elif known_ts_pairs:
                raw_ts = [raw for _, raw in known_ts_pairs]
                start_ts = min(raw_ts)
                end_ts = max(raw_ts)
            else:
                start_ts = None
                end_ts = None
            ep_type, ep_conf = _classify_episode_type(chunk, is_first_in_conversation=(idx == 0))
            counts = dict(Counter(e.category for e in chunk))
            ep_id = _deterministic_episode_id(
                algorithm_version,
                chunk[0].project_id,
                conv_id,
                first_seq,
                last_seq,
            )
            episodes.append(
                DevelopmentEpisode(
                    episode_id=ep_id,
                    project_id=chunk[0].project_id,
                    conversation_id=conv_id,
                    parent_conversation_id=chunk[0].parent_conversation_id,
                    is_subagent=chunk[0].is_subagent,
                    episode_type=ep_type,
                    title=_build_episode_title(ep_type, titles.get(conv_id, ""), chunk),
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    timestamp_known=ts_known,
                    first_sequence_number=first_seq,
                    last_sequence_number=last_seq,
                    event_count=len(chunk),
                    source_event_ids=tuple(e.source_event_id for e in chunk),
                    work_event_ids=tuple(e.work_event_id for e in chunk),
                    segmentation_reason=seg_reason,
                    classification_confidence=ep_conf,
                    category_counts=counts,
                )
            )

    return episodes

"""Extension interfaces for future Story analysis and content generation.

These protocols define clean boundaries for upcoming phases without
implementing external model APIs, multi-agent orchestration, or platform
publishing in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class TimelineSegment:
    """Future deterministic grouping of related conversation events."""

    segment_id: str
    conversation_id: str
    start_sequence: int
    end_sequence: int
    summary_hint: str = ""


@dataclass(frozen=True)
class StoryCandidate:
    """Future evidence-backed development story extracted from a project."""

    story_id: str
    project_id: str
    title: str
    evidence_event_ids: tuple[str, ...]
    mode: str = "retrospective"  # "retrospective" | "live"


class AIProviderAdapter(Protocol):
    """Configurable single-model adapter interface (to be implemented later)."""

    def generate(self, prompt: str, *, context: dict[str, Any] | None = None) -> str: ...


class ConversationAnalyzer(Protocol):
    """Deterministic event grouping and timeline reconstruction interface."""

    def segment_conversation(self, events: list[dict[str, Any]]) -> list[TimelineSegment]: ...


class StoryExtractor(Protocol):
    """Evidence-backed story extraction interface."""

    def extract_stories(self, project_id: str, segments: list[TimelineSegment]) -> list[StoryCandidate]: ...


class ContentGenerator(Protocol):
    """Platform-specific draft generation interface (X, Reddit, Discord)."""

    def generate_draft(
        self,
        story: StoryCandidate,
        *,
        platform: str,
        ai_provider: AIProviderAdapter | None = None,
    ) -> dict[str, Any]: ...

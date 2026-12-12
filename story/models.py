"""Domain models and validation result types for Story."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation failure discovered before import."""

    code: str
    message: str
    location: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "location": self.location,
        }


@dataclass
class ImportResult:
    """Outcome of a PKA export import attempt."""

    status: str  # "SUCCESS", "SKIPPED_UNCHANGED", "FAILED"
    project_id: str
    project_name: str = ""
    manifest_sha256: str = ""
    conversation_count: int = 0
    parent_count: int = 0
    subagent_count: int = 0
    event_count: int = 0
    artifact_count: int = 0
    replaced_conversations: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "project_id": self.project_id,
            "project_name": self.project_name,
            "manifest_sha256": self.manifest_sha256,
            "conversation_count": self.conversation_count,
            "parent_count": self.parent_count,
            "subagent_count": self.subagent_count,
            "event_count": self.event_count,
            "artifact_count": self.artifact_count,
            "replaced_conversations": self.replaced_conversations,
            "issues": [issue.to_dict() for issue in self.issues],
            "message": self.message,
        }

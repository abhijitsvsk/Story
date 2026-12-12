"""Deterministic development event classification engine for Story.

Preserves all original PKA classifications and distinguishes between raw
source records, assistant claims, tool calls, and inferred subtypes for
ambiguous GENERIC events.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

ALGORITHM_VERSION = "5.1.0"

EVENT_CATEGORIES = (
    "USER_REQUIREMENT",
    "USER_DECISION",
    "ASSISTANT_PLAN",
    "ASSISTANT_CLAIM",
    "TOOL_CALL",
    "TOOL_RESULT",
    "ERROR",
    "TEST_EXECUTION",
    "TEST_RESULT",
    "FILE_OPERATION",
    "VERIFICATION",
    "SUBAGENT_ACTIVITY",
    "SYSTEM_CONTEXT",
    "UNKNOWN",
)

EVIDENCE_TYPES = (
    "user_message",
    "assistant_response",
    "tool_call",
    "tool_result",
    "archived_artifact",
    "independent_verification_record",
    "inference",
)

FILE_OP_TOOLS = frozenset(
    {
        "read_file",
        "view_file",
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "list_dir",
        "find_by_name",
        "grep_search",
        "view_file_outline",
        "view_code_item",
        "read_terminal",
    }
)

COMMAND_TOOLS = frozenset(
    {
        "run_command",
        "execute_command",
        "bash",
        "shell",
        "terminal",
    }
)

SUBAGENT_TOOLS = frozenset(
    {
        "send_message",
        "spawn_subagent",
        "run_subagent",
        "task",
        "dispatch_subagent",
    }
)

TEST_CMD_RE = re.compile(
    r"\b(pytest|py\.test|unittest|npm\s+test|pnpm\s+test|yarn\s+test|vitest|jest|cargo\s+test|go\s+test|tox|nox|playwright\s+test)\b",
    re.IGNORECASE,
)

VERIFY_CMD_RE = re.compile(
    r"\b(ruff|mypy|flake8|eslint|tsc|black\s+--check|verify|audit|smoke)\b",
    re.IGNORECASE,
)

EXPLICIT_DECISION_PHRASES_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"i\s+(?:explicitly\s+)?(?:approve|approved|authorize|authorized|reject|rejected|decide|decided|select|selected|choose|chose|confirm|confirmed)\b"
    r"|we\s+(?:will\s+use|decided|approved|selected|chose)\b"
    r"|let'?s\s+go\s+with\b"
    r"|record\s+my\s+explicit\s+(?:human\s+)?approvals?\b"
    r"|\*{0,2}AUTH-\d+\s*[—\-:]\s*(?:APPROVED|REJECTED)\*{0,2}"
    r")",
    re.IGNORECASE,
)

SHORT_APPROVAL_RE = re.compile(
    r"^\s*(?:yes[,.!]?\s*)?(?:approved|i\s+approve|proceed\s+with|go\s+ahead\s+with|let'?s\s+go\s+with|i\s+reject|rejected|confirmed)\b",
    re.IGNORECASE,
)

QUESTION_CONFIRM_RE = re.compile(
    r"^\s*(?:should\s+we|can\s+you\s+confirm|could\s+you\s+confirm|do\s+you\s+want|would\s+you\s+like|which\s+option|are\s+you\s+sure)\b",
    re.IGNORECASE,
)

SPEC_SECTION_RE = re.compile(
    r"(?:^|\n)\s*#{1,3}\s+(?:objective|requirements?|scope|context|constraints?|tasks?|acceptance|verification|deliverables?)\b",
    re.IGNORECASE,
)

SECRET_KEY_RE = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|auth(?:orization)?|credential|private[_-]?key|cookie|session[_-]?id)",
    re.IGNORECASE,
)

SECRET_VALUE_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})",
)

ASSISTANT_PLAN_RE = re.compile(
    r"\b(plan|next\s+steps?|approach|strategy|architecture|i\s+will\s+|i'll\s+|we\s+will\s+|let\s+me\s+|step\s+\d+|phase\s+\d+)\b",
    re.IGNORECASE,
)

ASSISTANT_CLAIM_RE = re.compile(
    r"\b(implemented|completed|fixed|created|updated|passed|verified|ready|finished|added|resolved|built|summary)\b",
    re.IGNORECASE,
)

GENERIC_TEST_OUTPUT_RE = re.compile(
    r"(test\s+session\s+starts|collected\s+\d+\s+items|\d+\s+passed(?:,\s+\d+\s+failed)?|FAILED\s+tests/|===+\s+\d+\s+(?:passed|failed))",
    re.IGNORECASE,
)

GENERIC_ERROR_OUTPUT_RE = re.compile(
    r"(Traceback\s+\(most\s+recent\s+call\s+last\)|Command\s+exited\s+with\s+code\s+[1-9]\d*|SyntaxError:|OperationalError:|AssertionError:|Exception:)",
    re.IGNORECASE,
)

GENERIC_COMMAND_OUTPUT_RE = re.compile(
    r"(Command\s+exited\s+with\s+code\s+\d+|Command\s+output:|Exit\s+code:\s*\d+)",
    re.IGNORECASE,
)

GENERIC_FILE_MOD_RE = re.compile(
    r"(Made\s+\d+\s+replacement|Edited\s+file|Wrote\s+to\s+file|Created\s+file|File\s+modified|Successfully\s+wrote)",
    re.IGNORECASE,
)

GENERIC_FILE_INSPECT_RE = re.compile(
    r"(Showing\s+lines\s+\d+-\d+|File\s+Path:\s*`?file://|Directory:\s+[A-Za-z]:\\|Total\s+lines:)",
    re.IGNORECASE,
)

GENERIC_BG_TASK_RE = re.compile(
    r"(Message\s+sent\s+to\s+|Background\s+task|TaskId\b|The\s+tool's\s+output\s+was\s+truncated)",
    re.IGNORECASE,
)

TEST_RESULT_RE = re.compile(
    r"\b(\d+\s+passed|\d+\s+failed|tests?\s+passed|tests?\s+failed|all\s+tests\s+pass)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClassifiedWorkEvent:
    work_event_id: str
    project_id: str
    conversation_id: str
    parent_conversation_id: str | None
    is_subagent: bool
    source_event_id: str
    sequence_number: int
    timestamp: str | None
    timestamp_source: str | None
    timestamp_known: bool
    original_type: str
    original_role: str
    original_content_type: str
    original_confidence: str | None
    category: str
    inferred_subtype: str | None
    classification_confidence: str
    classification_reason: str
    evidence_type: str
    is_ambiguous: bool
    is_claim_only: bool
    text_preview: str


def _extract_cmd_text(tc: Any) -> str:
    if not isinstance(tc, dict):
        return ""
    args = tc.get("args")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return args
    if isinstance(args, dict):
        return str(args.get("CommandLine") or args.get("command") or "")
    return ""


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _extract_user_request_body(text: str) -> str:
    """Extract the inner <USER_REQUEST> body, ignoring trailing metadata wrappers."""
    match = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    cleaned = re.sub(r"</?(?:USER_REQUEST|ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>", " ", text)
    return cleaned.strip()


def _classify_user_input(text: str) -> tuple[str, str]:
    """Distinguish explicit USER_DECISION from USER_REQUIREMENT using structure & context."""
    body = _extract_user_request_body(text)
    if not body:
        return "USER_REQUIREMENT", "Empty user input"

    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""

    # Questions asking for confirmation without deciding are requirements/clarifications
    if len(lines) <= 3 and (QUESTION_CONFIRM_RE.match(first_line) or body.rstrip().endswith("?")):
        if not EXPLICIT_DECISION_PHRASES_RE.search(body):
            return "USER_REQUIREMENT", "User message asks a question or requests confirmation without deciding"

    # Short direct approvals/selections/rejections
    if len(lines) <= 3 and SHORT_APPROVAL_RE.match(first_line):
        return "USER_DECISION", "Short explicit user approval, selection, or rejection"

    # Multi-section task specifications (<USER_REQUEST> with ## Objective / ## Requirements / etc.)
    is_task_spec = bool(SPEC_SECTION_RE.search(body))
    lead_lines = [ln for ln in lines if not ln.startswith("#")][:5]
    lead_block = "\n".join(lead_lines)

    if is_task_spec:
        # Only classify a task spec as USER_DECISION if the lead lines explicitly state a decision/approval
        if EXPLICIT_DECISION_PHRASES_RE.search(lead_block):
            return "USER_DECISION", "User specification opens with explicit approval, authorization, or decision"
        return "USER_REQUIREMENT", "Structured task specification or requirement prompt"

    # Non-spec multi-line user messages: require explicit first-person decision phrasing in lead or approval block
    if EXPLICIT_DECISION_PHRASES_RE.search(lead_block) or re.search(
        r"(?:^|\n)\s*\*{0,2}AUTH-\d+\s*[—\-:]\s*(?:APPROVED|REJECTED)\*{0,2}", body, re.IGNORECASE
    ):
        return "USER_DECISION", "User message contains explicit approval, selection, or rejection statement"

    return "USER_REQUIREMENT", "User message expressing a request, constraint, or instruction"


def _redact_secret_text(value: str) -> str:
    return SECRET_VALUE_RE.sub("[REDACTED]", value)


def _shorten_path_target(raw_path: str) -> str:
    norm = raw_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 3:
        return norm
    return "/".join(parts[-3:])


def _summarize_tool_calls(tool_calls: list[Any], *, max_len: int = 200) -> str:
    """Build a concise, secret-safe summary of structured tool calls."""
    if not tool_calls:
        return ""

    summaries: list[str] = []
    target_path_keys = (
        "AbsolutePath",
        "TargetFile",
        "Path",
        "path",
        "file_path",
        "SearchPath",
        "DirectoryPath",
    )
    cmd_keys = ("CommandLine", "command", "cmd")
    query_keys = ("Query", "query", "Pattern", "pattern", "Recipient", "Role", "TypeName", "TaskId")

    for tc in tool_calls[:3]:
        if not isinstance(tc, dict):
            continue
        name = str(tc.get("name") or "").strip() or "unnamed_tool"
        args = tc.get("args")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}

        target = ""
        if isinstance(args, dict):
            for k in target_path_keys:
                val = args.get(k)
                if isinstance(val, str) and val.strip():
                    target = _shorten_path_target(_redact_secret_text(val.strip()))
                    break
            if not target:
                for k in cmd_keys:
                    val = args.get(k)
                    if isinstance(val, str) and val.strip():
                        cmd_clean = " ".join(_redact_secret_text(val.strip()).split())
                        target = cmd_clean[:80] + ("..." if len(cmd_clean) > 80 else "")
                        break
            if not target:
                for k in query_keys:
                    val = args.get(k)
                    if isinstance(val, str) and val.strip():
                        q_clean = " ".join(_redact_secret_text(val.strip()).split())
                        target = q_clean[:60] + ("..." if len(q_clean) > 60 else "")
                        break
            if not target:
                for k, val in args.items():
                    if k in {"toolAction", "toolSummary"}:
                        continue
                    if SECRET_KEY_RE.search(str(k)):
                        target = f"{k}=[REDACTED]"
                        break
                    if isinstance(val, (str, int, float, bool)) and str(val).strip():
                        v_clean = " ".join(_redact_secret_text(str(val).strip()).split())
                        target = f"{k}={v_clean[:40]}"
                        break

        summaries.append(f"{name}: {target}" if target else name)

    result = "; ".join(summaries)
    if len(tool_calls) > 3:
        result = f"{result} (+{len(tool_calls) - 3} more)"
    if len(result) > max_len:
        result = result[: max_len - 3].rstrip() + "..."
    return result


def _infer_generic_subtype(text: str) -> tuple[str, str]:
    """Infer an analytical subtype for an ambiguous GENERIC event without upgrading it."""
    if GENERIC_TEST_OUTPUT_RE.search(text):
        return (
            "possible_test_output",
            "Ambiguous GENERIC content matches test runner output pattern; not a verified test result",
        )
    if GENERIC_ERROR_OUTPUT_RE.search(text):
        return (
            "possible_error_output",
            "Ambiguous GENERIC content matches error/traceback/non-zero exit pattern",
        )
    if GENERIC_COMMAND_OUTPUT_RE.search(text):
        return (
            "possible_command_output",
            "Ambiguous GENERIC content matches command execution output pattern",
        )
    if GENERIC_FILE_MOD_RE.search(text):
        return (
            "possible_file_modification_output",
            "Ambiguous GENERIC content matches file modification output pattern",
        )
    if GENERIC_FILE_INSPECT_RE.search(text):
        return (
            "possible_file_inspection_output",
            "Ambiguous GENERIC content matches file/directory inspection output pattern",
        )
    if GENERIC_BG_TASK_RE.search(text):
        return (
            "possible_background_task_result",
            "Ambiguous GENERIC content matches background/messaging/truncated tool output pattern",
        )
    return (
        "unclassified_content",
        "Ambiguous GENERIC content does not match a known output pattern",
    )


def _deterministic_work_event_id(source_event_id: str, algorithm_version: str) -> str:
    digest = hashlib.sha256(f"{algorithm_version}:{source_event_id}".encode("utf-8")).hexdigest()[:16]
    return f"we-{digest}"


def classify_event(
    row: dict[str, Any],
    *,
    algorithm_version: str = ALGORITHM_VERSION,
) -> ClassifiedWorkEvent:
    """Deterministically classify a single conversation_events row."""
    source_event_id = row["event_id"]
    original_type = row["original_type"]
    original_role = row["role"]
    original_content_type = row["content_type"]
    original_confidence = row.get("classification_confidence")
    timestamp = row.get("timestamp") or None
    timestamp_known = bool(timestamp and str(timestamp).strip())

    raw_content = row.get("content_json", "null")
    content = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
    raw_tool_calls = row.get("tool_calls_json", "[]")
    tool_calls = json.loads(raw_tool_calls) if isinstance(raw_tool_calls, str) else (raw_tool_calls or [])

    text = _extract_text(content)
    if text.strip():
        preview = text.strip().replace("\r\n", "\n")[:240]
    elif tool_calls:
        preview = _summarize_tool_calls(tool_calls)
    else:
        preview = ""

    category = "UNKNOWN"
    inferred_subtype: str | None = None
    confidence = "low"
    reason = "Unclassified event"
    evidence_type = "inference"
    is_ambiguous = False
    is_claim_only = False

    # 1. Conservative handling for GENERIC / unknown ambiguous events
    if original_type == "GENERIC" or original_content_type == "generic_event":
        inferred_subtype, reason = _infer_generic_subtype(text)
        category = "UNKNOWN"
        confidence = "ambiguous"
        evidence_type = "inference"
        is_ambiguous = True
        is_claim_only = False

    # 2. Explicit error events
    elif original_type == "ERROR_MESSAGE" or original_content_type == "error":
        category = "ERROR"
        confidence = "high"
        reason = f"Original event type {original_type} ({original_content_type})"
        evidence_type = "inference"

    # 3. Context checkpoints & system messages
    elif original_type in {"CHECKPOINT", "SYSTEM_MESSAGE"} or original_role == "system":
        if "subagent" in text.lower() or "sender=" in text.lower():
            category = "SUBAGENT_ACTIVITY"
            confidence = "medium"
            reason = "System message referencing subagent communication"
        else:
            category = "SYSTEM_CONTEXT"
            confidence = "high"
            reason = f"System/checkpoint record ({original_type})"
        evidence_type = "inference"

    # 4. User messages -> USER_DECISION or USER_REQUIREMENT
    elif original_type == "USER_INPUT" or original_role == "user":
        category, reason = _classify_user_input(text)
        confidence = "high"
        evidence_type = "user_message"

    # 5. Explicit TOOL_RESULT events (if present in future/synthetic exports)
    elif original_type == "TOOL_RESULT" or original_content_type == "tool_result":
        if GENERIC_ERROR_OUTPUT_RE.search(text):
            category = "ERROR"
            reason = "Tool result contains error/failure pattern"
        elif TEST_RESULT_RE.search(text):
            category = "TEST_RESULT"
            reason = "Tool result reports test counts/outcome"
        else:
            category = "TOOL_RESULT"
            reason = "Recorded tool execution result"
        confidence = "high"
        evidence_type = "tool_result"

    # 6. Assistant / Planner responses (tool calls vs text claims/plans)
    elif original_type == "PLANNER_RESPONSE" or original_role == "assistant":
        if tool_calls:
            tool_names = [str(tc.get("name", "")).strip() for tc in tool_calls if isinstance(tc, dict)]
            cmd_texts = " ".join(_extract_cmd_text(tc) for tc in tool_calls)
            if any(name in COMMAND_TOOLS for name in tool_names) and TEST_CMD_RE.search(cmd_texts):
                category = "TEST_EXECUTION"
                reason = f"Command tool call matching test runner ({', '.join(tool_names)})"
            elif any(name in COMMAND_TOOLS for name in tool_names) and VERIFY_CMD_RE.search(cmd_texts):
                category = "VERIFICATION"
                reason = f"Command tool call matching verification/lint/audit ({', '.join(tool_names)})"
            elif any(name in FILE_OP_TOOLS for name in tool_names):
                category = "FILE_OPERATION"
                reason = f"File operation tool call ({', '.join(tool_names)})"
            elif any(name in SUBAGENT_TOOLS for name in tool_names):
                category = "SUBAGENT_ACTIVITY"
                reason = f"Subagent/messaging tool call ({', '.join(tool_names)})"
            else:
                category = "TOOL_CALL"
                reason = f"Recorded tool call ({', '.join(tool_names) or 'unnamed'})"
            confidence = "high"
            evidence_type = "tool_call"
            is_claim_only = False
        else:
            if not text.strip():
                category = "UNKNOWN"
                confidence = "low"
                reason = "Empty assistant response without tool calls"
                evidence_type = "assistant_response"
                is_ambiguous = True
            elif ASSISTANT_PLAN_RE.search(text):
                category = "ASSISTANT_PLAN"
                confidence = "high"
                reason = "Assistant message proposing plan or next steps"
                evidence_type = "assistant_response"
                is_claim_only = True
            elif ASSISTANT_CLAIM_RE.search(text):
                category = "ASSISTANT_CLAIM"
                confidence = "high"
                reason = "Assistant message stating implementation or result claim (unverified)"
                evidence_type = "assistant_response"
                is_claim_only = True
            else:
                category = "ASSISTANT_CLAIM"
                confidence = "medium"
                reason = "Assistant response treated as unverified statement/claim"
                evidence_type = "assistant_response"
                is_claim_only = True

    return ClassifiedWorkEvent(
        work_event_id=_deterministic_work_event_id(source_event_id, algorithm_version),
        project_id=row["project_id"],
        conversation_id=row["conversation_id"],
        parent_conversation_id=row.get("parent_conversation_id"),
        is_subagent=bool(row.get("is_subagent")),
        source_event_id=source_event_id,
        sequence_number=int(row["sequence_number"]),
        timestamp=timestamp,
        timestamp_source=row.get("timestamp_source"),
        timestamp_known=timestamp_known,
        original_type=original_type,
        original_role=original_role,
        original_content_type=original_content_type,
        original_confidence=original_confidence,
        category=category,
        inferred_subtype=inferred_subtype,
        classification_confidence=confidence,
        classification_reason=reason,
        evidence_type=evidence_type,
        is_ambiguous=is_ambiguous,
        is_claim_only=is_claim_only,
        text_preview=preview,
    )

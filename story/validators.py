"""Deterministic claim, retrospective-date, and platform validators for Story."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from story.privacy import SanitisedOutboundPayload

URL_RE = re.compile(r"https?://\S+")
NUMBER_TOKEN_RE = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d.,])")
PATH_TOKEN_RE = re.compile(r"(?:[A-Za-z0-9_.-]+[\\/])+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}")
VERSION_TOKEN_RE = re.compile(r"\bv?\d+\.\d+\.\d+\b")
TECHNICAL_DETAIL_RE = re.compile(
    r"```[^\n]*\n[\s\S]+?```|`[^`\n]+`|"
    r"\b[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)+\b|"
    r"\b(?:JSONL|JSON|SQL|FIFO|HTTP|HTTPS|TCP|SMTP|REST|WAL|UUID|PostgreSQL|SQLite|Python)\b",
    re.IGNORECASE,
)
LOG_ASSERTION_RE = re.compile(
    r"\b(?:the|our|application|server|error|debug)\s+logs?\b|\blogs?\s+(?:showed|confirmed|recorded)\b",
    re.IGNORECASE,
)
RETROSPECTIVE_PRESENT_RE = re.compile(
    r"\b(just\s+built|working\s+on\s+this\s+today|shipped\s+today|launched\s+today|built\s+this\s+week|this\s+week\s+we)\b",
    re.IGNORECASE,
)


def extract_numeric_tokens(text: str) -> set[str]:
    """Extract complete numeric values, normalizing thousands separators (e.g. 1,200 -> 1200)."""
    if not text:
        return set()
    return {tok.replace(",", "") for tok in NUMBER_TOKEN_RE.findall(text)}


def _char_weight_x(ch: str) -> int:
    """Count ordinary code points with the twitter-text v3 weight ranges."""
    cp = ord(ch)
    if cp <= 4351 or 8192 <= cp <= 8205 or 8208 <= cp <= 8223 or 8242 <= cp <= 8247:
        return 1
    return 2


def count_x_weighted_chars(text: str) -> int:
    """Compute X weighted character count (URLs=23, emojis/CJK=2, standard=1)."""
    if not text:
        return 0
    text = unicodedata.normalize("NFC", text)
    total = 0
    pos = 0
    for match in URL_RE.finditer(text):
        prefix = text[pos : match.start()]
        total += sum(_char_weight_x(ch) for ch in prefix)
        url = match.group().rstrip(".,!?;:)")
        total += 23 + sum(_char_weight_x(ch) for ch in match.group()[len(url):])
        pos = match.end()
    total += sum(_char_weight_x(ch) for ch in text[pos:])
    return total


def uncovered_details(text: str, evidence: str) -> list[str]:
    """Flag unsupported literal specifics. Paraphrased claims still need human review."""
    issues = sorted(extract_numeric_tokens(text) - extract_numeric_tokens(evidence))
    evidence_folded = " ".join(evidence.casefold().split())
    matches = TECHNICAL_DETAIL_RE.findall(text) + PATH_TOKEN_RE.findall(text)
    for match in dict.fromkeys(matches):
        detail = match.strip("`")
        literal = " ".join(detail.casefold().split())
        if not literal or not re.search(rf"(?<!\w){re.escape(literal)}(?!\w)", evidence_folded):
            issues.append(match)
    if not re.search(r"\blogs?\b", evidence_folded):
        issues.extend(LOG_ASSERTION_RE.findall(text))
    return list(dict.fromkeys(issues))


def normalize_model_thread_flag(platform: str, output: dict[str, Any]) -> dict[str, Any]:
    """Derive missing layout metadata from the exact generated body."""
    if "is_thread" in output or not isinstance(output.get("body"), str):
        return output
    return {**output, "is_thread": platform == "x" and "\n---\n" in output["body"]}


def validate_generated_platform(platform: str, title: str, body: str, *, is_thread: bool) -> dict[str, Any]:
    """Apply the platform rules to the exact public body and enforce the thread contract."""
    segments = body.split("\n---\n")
    result = validate_platform_draft(platform, title, body, is_thread=is_thread)
    errors = result["errors"]
    if is_thread and (platform != "x" or len(segments) < 2 or not all(s.strip() for s in segments)):
        errors.append("X threads require at least two nonempty segments separated by a line with ---.")
    if platform == "x" and len(segments) > 1 and not is_thread:
        errors.append("Mark segmented X copy as a thread.")
    result["valid"] = not errors
    return result


def validate_platform_draft(
    platform: str,
    title_or_hook: str,
    body_text: str,
    *,
    is_thread: bool = False,
) -> dict[str, Any]:
    """Validate platform constraints for X, Reddit, or Discord."""
    platform = platform.lower().strip()
    warnings: list[str] = []
    errors: list[str] = []

    if platform == "x":
        if is_thread or "\n---\n" in body_text:
            segments = [seg for seg in body_text.split("\n---\n") if seg.strip()]
            segment_counts = [count_x_weighted_chars(seg) for seg in segments]
            max_seg = max(segment_counts) if segment_counts else 0
            valid = bool(segments) and all(c <= 280 for c in segment_counts)
            if not segments:
                errors.append("Thread body is empty.")
            for idx, cnt in enumerate(segment_counts, start=1):
                if cnt > 280:
                    errors.append(f"Thread post #{idx} exceeds 280 weighted characters ({cnt}/280).")
            return {
                "platform": "x",
                "is_thread": True,
                "segment_count": len(segments),
                "segment_weighted_counts": segment_counts,
                "weighted_char_count": max_seg,
                "limit": 280,
                "valid": valid,
                "errors": errors,
                "warnings": warnings,
            }

        weighted = count_x_weighted_chars(body_text)
        valid = 0 < weighted <= 280
        if weighted == 0:
            errors.append("Post body is empty.")
        elif weighted > 280:
            errors.append(f"X post exceeds 280 weighted characters ({weighted}/280).")
        return {
            "platform": "x",
            "is_thread": False,
            "weighted_char_count": weighted,
            "raw_char_count": len(body_text),
            "limit": 280,
            "valid": valid,
            "errors": errors,
            "warnings": warnings,
        }

    if platform == "reddit":
        title_len = len(title_or_hook.strip())
        body_len = len(body_text.strip())
        if title_len == 0:
            errors.append("Reddit post requires a non-empty title.")
        elif title_len > 300:
            errors.append(f"Reddit title exceeds 300 characters ({title_len}/300).")
        if body_len < 20:
            errors.append("Reddit post body is too short for technical depth (<20 chars).")
        if any(spam in body_text.lower() for spam in ("smash that like", "subscribe now", "100x your")):
            warnings.append("Promotional phrasing detected; consider a more restrained technical tone.")
        return {
            "platform": "reddit",
            "title_char_count": title_len,
            "body_char_count": body_len,
            "title_limit": 300,
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    if platform == "discord":
        body_len = len(body_text.strip())
        if body_len == 0:
            errors.append("Discord update cannot be empty.")
        elif body_len > 2000:
            errors.append(f"Discord message exceeds 2000 characters ({body_len}/2000).")
        return {
            "platform": "discord",
            "char_count": body_len,
            "limit": 2000,
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    return {
        "platform": platform,
        "valid": False,
        "errors": [f"Unsupported platform '{platform}'."],
        "warnings": [],
    }


def validate_generated_claims(
    payload: SanitisedOutboundPayload,
    title_or_hook: str,
    body_text: str,
    key_factual_claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically validate factual claims against supplied evidence and mode rules."""
    supplied_ids = set(payload.evidence_ids)
    evidence_by_id = {item["evidence_id"]: item for item in payload.evidence_items}
    evidence_corpus = json.dumps(payload.preview_json, ensure_ascii=False)

    allowed_numbers = extract_numeric_tokens(evidence_corpus)
    allowed_paths = {p.replace("\\", "/") for p in PATH_TOKEN_RE.findall(evidence_corpus)}
    allowed_versions = set(VERSION_TOKEN_RE.findall(evidence_corpus))

    invalid_evidence_ids: list[str] = []
    unsupported_claims: list[str] = []
    claim_only_claims: list[str] = []
    validated_claims: list[dict[str, Any]] = []

    for item in key_factual_claims:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim") or "").strip()
        cited = [str(eid).strip() for eid in (item.get("supporting_evidence_ids") or []) if str(eid).strip()]
        bad_ids = [eid for eid in cited if eid not in supplied_ids]
        valid_ids = [eid for eid in cited if eid in supplied_ids]

        if bad_ids:
            invalid_evidence_ids.extend(bad_ids)

        status = "supported"
        if not valid_ids:
            status = "unsupported"
            unsupported_claims.append(claim_text or "<empty claim>")
        else:
            ev_objs = [evidence_by_id[eid] for eid in valid_ids]
            if all(e.get("is_claim_only") for e in ev_objs):
                status = "claim_only"
                claim_only_claims.append(claim_text)
            elif any(e.get("is_ambiguous") for e in ev_objs):
                status = "ambiguous_support"

        validated_claims.append(
            {
                "claim": claim_text,
                "supporting_evidence_ids": valid_ids,
                "invalid_evidence_ids": bad_ids,
                "validation_status": status,
            }
        )

    draft_text = f"{title_or_hook}\n{body_text}"
    draft_numbers = extract_numeric_tokens(draft_text)
    draft_paths = {p.replace("\\", "/") for p in PATH_TOKEN_RE.findall(draft_text)}
    draft_versions = set(VERSION_TOKEN_RE.findall(draft_text))

    # Allow thread markers like "1/3" if needed? No, flag any ungrounded numbers/paths/versions for review.
    ungrounded_numbers = sorted(draft_numbers - allowed_numbers)
    ungrounded_paths = sorted(draft_paths - allowed_paths)
    ungrounded_versions = sorted(draft_versions - allowed_versions)

    retrospective_violations: list[str] = []
    if payload.storytelling_mode == "retrospective":
        for m in RETROSPECTIVE_PRESENT_RE.finditer(draft_text):
            phrase = m.group(0)
            if phrase.lower() not in evidence_corpus.lower():
                retrospective_violations.append(phrase)

    warnings: list[str] = []
    if invalid_evidence_ids:
        warnings.append(f"Invalid/unknown evidence ID(s) cited: {', '.join(sorted(set(invalid_evidence_ids)))}")
    if unsupported_claims:
        warnings.append(f"{len(unsupported_claims)} claim(s) lack valid supporting evidence IDs.")
    if claim_only_claims:
        warnings.append(f"{len(claim_only_claims)} claim(s) rely solely on unverified assistant statements.")
    if ungrounded_numbers:
        warnings.append(f"Numbers not found in supplied evidence: {', '.join(ungrounded_numbers[:8])}")
    if ungrounded_paths:
        warnings.append(f"File paths not found in supplied evidence: {', '.join(ungrounded_paths[:5])}")
    if ungrounded_versions:
        warnings.append(f"Versions not found in supplied evidence: {', '.join(ungrounded_versions[:5])}")
    if retrospective_violations:
        warnings.append(
            f"Retrospective mode warning: present-tense phrasing detected ({', '.join(sorted(set(retrospective_violations)))})"
        )
    if payload.claim_status in {"NEEDS_REVIEW", "INFERRED"}:
        warnings.append(f"Source candidate has claim_status={payload.claim_status}; human review required.")

    needs_review = bool(
        invalid_evidence_ids
        or unsupported_claims
        or ungrounded_numbers
        or ungrounded_paths
        or ungrounded_versions
        or retrospective_violations
        or payload.claim_status != "SUPPORTED"
    )

    return {
        "valid": not bool(invalid_evidence_ids or unsupported_claims),
        "needs_review": needs_review,
        "validated_claims": validated_claims,
        "invalid_evidence_ids": sorted(set(invalid_evidence_ids)),
        "unsupported_claims": unsupported_claims,
        "claim_only_claims": claim_only_claims,
        "ungrounded_numbers": ungrounded_numbers,
        "ungrounded_paths": ungrounded_paths,
        "ungrounded_versions": ungrounded_versions,
        "retrospective_violations": sorted(set(retrospective_violations)),
        "warnings": warnings,
    }

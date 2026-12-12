"""Draft generation, immutable versioning, revision, and exact-hash review workflow."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from story.ai_provider import (
    AIProviderAdapter,
    ProviderConfigurationError,
    ProviderExecutionError,
    get_provider_adapter,
)
from story.db import db_session, init_db
from story.privacy import (
    PROMPT_VERSION,
    ExternalConsentError,
    build_sanitised_payload,
    sanitise_text,
)
from story.validators import validate_generated_claims, validate_platform_draft


class CandidateEligibilityError(ValueError):
    """Raised when a candidate is ineligible or missing required warning acknowledgement."""


class DraftConflictError(ValueError):
    """Raised when a review targets a stale version or mismatched content hash."""


def compute_content_hash(title_or_hook: str, body_text: str) -> str:
    """Compute canonical SHA-256 hash of draft text."""
    return hashlib.sha256(f"{title_or_hook}\n{body_text}".encode("utf-8")).hexdigest()


def check_candidate_eligibility(claim_status: str, *, explicit_warning_ack: bool = False) -> None:
    """Enforce Phase 6 candidate eligibility and warning-acknowledgement rules."""
    if claim_status == "UNRESOLVED":
        raise CandidateEligibilityError(
            "UNRESOLVED candidates are excluded from draft generation and allowed for inspection only."
        )
    if claim_status in {"NEEDS_REVIEW", "INFERRED"} and not explicit_warning_ack:
        raise CandidateEligibilityError(
            f"Candidate has claim_status={claim_status}; explicit selection and warning acknowledgement are required."
        )


def _record_model_run(
    conn: Any,
    *,
    draft_id: str | None,
    version_id: str | None,
    project_id: str,
    candidate_id: str,
    provider: str,
    model_name: str,
    is_external: bool,
    consent_granted: bool,
    duration_ms: int,
    status: str,
    usage_metadata: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> str:
    run_id = f"mrun-{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO model_runs (
            run_id, draft_id, version_id, project_id, candidate_id,
            provider, model_name, is_external, consent_granted,
            duration_ms, status, usage_metadata_json, error_message, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            draft_id,
            version_id,
            project_id,
            candidate_id,
            provider,
            model_name,
            1 if is_external else 0,
            1 if consent_granted else 0,
            duration_ms,
            status,
            json.dumps(usage_metadata or {}, ensure_ascii=False),
            error_message,
            now,
        ),
    )
    return run_id


def generate_draft(
    db_path: Path,
    candidate_id: str,
    *,
    platform: str = "x",
    provider: str = "synthetic_mock",
    model_name: str | None = None,
    adapter: AIProviderAdapter | None = None,
    style_instructions: str = "",
    style_samples: list[str] | None = None,
    explicit_warning_ack: bool = False,
    external_consent_granted: bool = False,
    is_thread: bool = False,
) -> dict[str, Any]:
    """Generate a new evidence-backed draft (version 1) for a selected story candidate."""
    init_db(db_path)
    payload = build_sanitised_payload(
        db_path,
        candidate_id,
        platform=platform,
        style_instructions=style_instructions,
        style_samples=style_samples,
    )
    check_candidate_eligibility(payload.claim_status, explicit_warning_ack=explicit_warning_ack)

    active_adapter = adapter or get_provider_adapter(provider, model_name=model_name)
    if active_adapter.is_external and not external_consent_granted:
        raise ExternalConsentError(
            f"External provider '{active_adapter.provider_name}' requires explicit user consent before sending data."
        )
    if active_adapter.is_external:
        raise ProviderConfigurationError("Use Story Series for hosted generation with the free route policy.")

    try:
        resp = active_adapter.generate(payload.system_prompt, payload.user_prompt)
    except (ProviderConfigurationError, ProviderExecutionError) as exc:
        with db_session(db_path) as conn:
            with conn:
                _record_model_run(
                    conn,
                    draft_id=None,
                    version_id=None,
                    project_id=payload.project_id,
                    candidate_id=candidate_id,
                    provider=active_adapter.provider_name,
                    model_name=active_adapter.model_name,
                    is_external=active_adapter.is_external,
                    consent_granted=external_consent_granted,
                    duration_ms=0,
                    status="FAILED",
                    error_message=str(exc),
                )
        raise

    parsed = resp.parsed_json
    title_or_hook = str(parsed.get("title_or_hook") or "").strip()
    body_text = str(parsed.get("body_text") or "").strip()
    factual_claims = parsed.get("key_factual_claims") or []
    if not isinstance(factual_claims, list):
        factual_claims = []

    claim_validation = validate_generated_claims(payload, title_or_hook, body_text, factual_claims)
    platform_validation = validate_platform_draft(payload.platform, title_or_hook, body_text, is_thread=is_thread)
    content_hash = compute_content_hash(title_or_hook, body_text)

    draft_id = f"draft-{uuid.uuid4().hex[:12]}"
    version_id = f"dver-{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    platform_metadata = {
        "narrative_approach": str(parsed.get("narrative_approach") or ""),
        "unsupported_or_uncertain_details": parsed.get("unsupported_or_uncertain_details") or [],
        "model_warnings": parsed.get("warnings") or [],
        "is_thread": is_thread or ("\n---\n" in body_text),
    }

    with db_session(db_path) as conn:
        with conn:
            inserted = conn.execute(
                """
                INSERT INTO content_drafts (
                    draft_id, project_id, candidate_id, platform, storytelling_mode,
                    current_version_number, current_version_id, status, created_at, updated_at
                )
                SELECT ?, project_id, candidate_id, ?, ?, 1, ?, 'pending_review', ?, ?
                FROM story_candidates
                WHERE project_id = ? AND candidate_id = ?
                """,
                (
                    draft_id,
                    payload.platform,
                    payload.storytelling_mode,
                    version_id,
                    now,
                    now,
                    payload.project_id,
                    candidate_id,
                ),
            )
            if inserted.rowcount != 1:
                raise DraftConflictError("The source candidate is no longer available. Select a current candidate.")
            conn.execute(
                """
                INSERT INTO draft_versions (
                    version_id, draft_id, version_number, title_or_hook, body_text, platform,
                    platform_metadata_json, evidence_snapshot_json, factual_claims_json,
                    claim_validation_json, platform_validation_json, style_instructions,
                    model_provider, model_name, prompt_version, content_hash, created_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    draft_id,
                    title_or_hook,
                    body_text,
                    payload.platform,
                    json.dumps(platform_metadata, ensure_ascii=False),
                    json.dumps(
                        {
                            "payload_sha256": payload.payload_sha256,
                            "evidence_ids": list(payload.evidence_ids),
                            "evidence_items": payload.evidence_items,
                            "redaction_count": payload.redaction_count,
                            "excluded_thinking_count": payload.excluded_thinking_count,
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(factual_claims, ensure_ascii=False),
                    json.dumps(claim_validation, ensure_ascii=False),
                    json.dumps(platform_validation, ensure_ascii=False),
                    payload.style_instructions,
                    resp.provider,
                    resp.model_name,
                    PROMPT_VERSION,
                    content_hash,
                    now,
                ),
            )
            _record_model_run(
                conn,
                draft_id=draft_id,
                version_id=version_id,
                project_id=payload.project_id,
                candidate_id=candidate_id,
                provider=resp.provider,
                model_name=resp.model_name,
                is_external=active_adapter.is_external,
                consent_granted=external_consent_granted,
                duration_ms=resp.duration_ms,
                status="SUCCESS",
                usage_metadata=resp.usage_metadata,
            )

    return get_draft_detail(db_path, draft_id) or {}


def revise_draft(
    db_path: Path,
    draft_id: str,
    *,
    edited_title: str | None = None,
    edited_body: str | None = None,
    style_instructions: str = "",
    style_samples: list[str] | None = None,
    regenerate_with_ai: bool = False,
    provider: str = "synthetic_mock",
    model_name: str | None = None,
    adapter: AIProviderAdapter | None = None,
    external_consent_granted: bool = False,
    is_thread: bool = False,
) -> dict[str, Any]:
    """Create a new immutable draft version, re-validate claims/platform, and invalidate prior approval."""
    init_db(db_path)
    with db_session(db_path) as conn:
        draft = conn.execute("SELECT * FROM content_drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        if draft is None:
            raise ValueError(f"Draft '{draft_id}' not found.")
        curr_ver = conn.execute(
            "SELECT * FROM draft_versions WHERE version_id = ?",
            (draft["current_version_id"],),
        ).fetchone()
        if curr_ver is None:
            raise ValueError(f"Current version for draft '{draft_id}' not found.")

    payload = build_sanitised_payload(
        db_path,
        draft["candidate_id"],
        platform=draft["platform"],
        style_instructions=style_instructions,
        style_samples=style_samples,
    )

    next_version_num = int(draft["current_version_number"]) + 1
    new_version_id = f"dver-{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    curr_claims = json.loads(curr_ver["factual_claims_json"] or "[]")
    curr_meta = json.loads(curr_ver["platform_metadata_json"] or "{}")

    if regenerate_with_ai:
        active_adapter = adapter or get_provider_adapter(provider, model_name=model_name)
        if active_adapter.is_external and not external_consent_granted:
            raise ExternalConsentError(
                f"External provider '{active_adapter.provider_name}' requires explicit user consent."
            )
        if active_adapter.is_external:
            raise ProviderConfigurationError("Use Story Series for hosted regeneration with the free route policy.")
        revision_prompt = (
            payload.user_prompt
            + "\n\nPRIOR_DRAFT:\n"
            + json.dumps(
                {
                    "title_or_hook": curr_ver["title_or_hook"],
                    "body_text": curr_ver["body_text"],
                    "revision_instructions": sanitise_text(style_instructions)[0],
                },
                ensure_ascii=False,
            )
        )
        try:
            resp = active_adapter.generate(payload.system_prompt, revision_prompt)
        except (ProviderConfigurationError, ProviderExecutionError) as exc:
            with db_session(db_path) as conn:
                with conn:
                    _record_model_run(
                        conn,
                        draft_id=draft_id,
                        version_id=None,
                        project_id=draft["project_id"],
                        candidate_id=draft["candidate_id"],
                        provider=active_adapter.provider_name,
                        model_name=active_adapter.model_name,
                        is_external=active_adapter.is_external,
                        consent_granted=external_consent_granted,
                        duration_ms=0,
                        status="FAILED",
                        error_message=str(exc),
                    )
            raise
        parsed = resp.parsed_json
        new_title = str(parsed.get("title_or_hook") or curr_ver["title_or_hook"]).strip()
        new_body = str(parsed.get("body_text") or curr_ver["body_text"]).strip()
        new_claims = parsed.get("key_factual_claims") if isinstance(parsed.get("key_factual_claims"), list) else curr_claims
        model_provider = resp.provider
        used_model = resp.model_name
        run_duration = resp.duration_ms
        run_usage = resp.usage_metadata
        is_ext_run = active_adapter.is_external
    else:
        new_title = (edited_title if edited_title is not None else curr_ver["title_or_hook"]).strip()
        new_body = (edited_body if edited_body is not None else curr_ver["body_text"]).strip()
        new_claims = curr_claims
        model_provider = "human_edit"
        used_model = "manual"
        run_duration = 0
        run_usage = {}
        is_ext_run = False

    claim_validation = validate_generated_claims(payload, new_title, new_body, new_claims)
    platform_validation = validate_platform_draft(
        draft["platform"],
        new_title,
        new_body,
        is_thread=is_thread or bool(curr_meta.get("is_thread")) or ("\n---\n" in new_body),
    )
    new_hash = compute_content_hash(new_title, new_body)

    with db_session(db_path) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO draft_versions (
                    version_id, draft_id, version_number, title_or_hook, body_text, platform,
                    platform_metadata_json, evidence_snapshot_json, factual_claims_json,
                    claim_validation_json, platform_validation_json, style_instructions,
                    model_provider, model_name, prompt_version, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_version_id,
                    draft_id,
                    next_version_num,
                    new_title,
                    new_body,
                    draft["platform"],
                    json.dumps(curr_meta, ensure_ascii=False),
                    json.dumps(
                        {
                            "payload_sha256": payload.payload_sha256,
                            "evidence_ids": list(payload.evidence_ids),
                            "evidence_items": payload.evidence_items,
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(new_claims, ensure_ascii=False),
                    json.dumps(claim_validation, ensure_ascii=False),
                    json.dumps(platform_validation, ensure_ascii=False),
                    payload.style_instructions,
                    model_provider,
                    used_model,
                    PROMPT_VERSION,
                    new_hash,
                    now,
                ),
            )
            # Invalidate any prior approval whenever a new version is created
            conn.execute(
                """
                UPDATE content_drafts
                SET current_version_number = ?,
                    current_version_id = ?,
                    status = 'pending_review',
                    updated_at = ?
                WHERE draft_id = ?
                """,
                (next_version_num, new_version_id, now, draft_id),
            )
            if regenerate_with_ai:
                _record_model_run(
                    conn,
                    draft_id=draft_id,
                    version_id=new_version_id,
                    project_id=draft["project_id"],
                    candidate_id=draft["candidate_id"],
                    provider=model_provider,
                    model_name=used_model,
                    is_external=is_ext_run,
                    consent_granted=external_consent_granted,
                    duration_ms=run_duration,
                    status="SUCCESS",
                    usage_metadata=run_usage,
                )

    return get_draft_detail(db_path, draft_id) or {}


def review_draft(
    db_path: Path,
    draft_id: str,
    *,
    decision: str,
    expected_content_hash: str,
    notes: str = "",
) -> dict[str, Any]:
    """Record a human review decision against an exact draft version & content_hash."""
    decision = decision.strip().lower()
    if decision not in {"approved", "rejected", "changes_requested"}:
        raise ValueError("Decision must be 'approved', 'rejected', or 'changes_requested'.")

    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    review_id = f"rev-{uuid.uuid4().hex[:12]}"

    with db_session(db_path) as conn:
        draft = conn.execute("SELECT * FROM content_drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        if draft is None:
            raise ValueError(f"Draft '{draft_id}' not found.")
        curr_ver = conn.execute(
            "SELECT * FROM draft_versions WHERE version_id = ?",
            (draft["current_version_id"],),
        ).fetchone()
        if curr_ver is None:
            raise ValueError(f"Current version for draft '{draft_id}' not found.")

        if curr_ver["content_hash"] != expected_content_hash:
            raise DraftConflictError(
                "Draft content hash changed since review was opened; refresh and review the latest version."
            )

        with conn:
            conn.execute(
                """
                INSERT INTO draft_reviews (
                    review_id, draft_id, version_id, version_number,
                    reviewed_content_hash, decision, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    draft_id,
                    curr_ver["version_id"],
                    curr_ver["version_number"],
                    curr_ver["content_hash"],
                    decision,
                    notes.strip(),
                    now,
                ),
            )
            conn.execute(
                "UPDATE content_drafts SET status = ?, updated_at = ? WHERE draft_id = ?",
                (decision, now, draft_id),
            )

    return get_draft_detail(db_path, draft_id) or {}


def list_project_drafts(db_path: Path, project_id: str) -> list[dict[str, Any]]:
    """List all content drafts for a project with current version summary."""
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                cd.*,
                COALESCE(sc.title, cd.candidate_id) AS candidate_title,
                sc.candidate_id IS NOT NULL AS candidate_available,
                sc.candidate_type,
                sc.claim_status AS candidate_claim_status,
                dv.title_or_hook,
                dv.content_hash,
                dv.model_provider,
                dv.model_name
            FROM content_drafts cd
            LEFT JOIN story_candidates sc ON sc.candidate_id = cd.candidate_id AND sc.project_id = cd.project_id
            LEFT JOIN draft_versions dv ON dv.version_id = cd.current_version_id
            WHERE cd.project_id = ?
            ORDER BY cd.updated_at DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_draft_detail(db_path: Path, draft_id: str) -> dict[str, Any] | None:
    """Return full draft detail including immutable versions, reviews, and model runs."""
    init_db(db_path)
    with db_session(db_path) as conn:
        draft_row = conn.execute(
            """
            SELECT
                cd.*,
                p.project_name,
                COALESCE(sc.title, cd.candidate_id) AS candidate_title,
                sc.candidate_id IS NOT NULL AS candidate_available,
                sc.candidate_type,
                sc.claim_status AS candidate_claim_status,
                sc.summary AS candidate_summary
            FROM content_drafts cd
            JOIN projects p ON p.project_id = cd.project_id
            LEFT JOIN story_candidates sc ON sc.candidate_id = cd.candidate_id AND sc.project_id = cd.project_id
            WHERE cd.draft_id = ?
            """,
            (draft_id,),
        ).fetchone()
        if draft_row is None:
            return None

        draft = dict(draft_row)
        version_rows = conn.execute(
            "SELECT * FROM draft_versions WHERE draft_id = ? ORDER BY version_number DESC",
            (draft_id,),
        ).fetchall()
        versions: list[dict[str, Any]] = []
        for v in version_rows:
            item = dict(v)
            item["platform_metadata"] = json.loads(item.pop("platform_metadata_json") or "{}")
            item["evidence_snapshot"] = json.loads(item.pop("evidence_snapshot_json") or "{}")
            item["factual_claims"] = json.loads(item.pop("factual_claims_json") or "[]")
            item["claim_validation"] = json.loads(item.pop("claim_validation_json") or "{}")
            item["platform_validation"] = json.loads(item.pop("platform_validation_json") or "{}")
            versions.append(item)

        review_rows = conn.execute(
            "SELECT * FROM draft_reviews WHERE draft_id = ? ORDER BY created_at DESC",
            (draft_id,),
        ).fetchall()
        run_rows = conn.execute(
            "SELECT * FROM model_runs WHERE draft_id = ? ORDER BY created_at DESC",
            (draft_id,),
        ).fetchall()

        draft["versions"] = versions
        draft["current_version"] = versions[0] if versions else None
        draft["previous_version"] = versions[1] if len(versions) > 1 else None
        draft["reviews"] = [dict(r) for r in review_rows]
        draft["model_runs"] = [dict(r) for r in run_rows]
        return draft

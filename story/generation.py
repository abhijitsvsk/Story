"""Ordered generation using the canonical prompt and immutable revision workflow."""

from pathlib import Path
from typing import Any
import json
import sqlite3

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from story import canonical
from story.ai_provider import (
    AIProviderAdapter,
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderPaymentOrBillingError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    SyntheticMockAdapter,
)
from story.db import db_session
from story.privacy import sanitise_text
from story.validators import normalize_model_thread_flag, uncovered_details


_HOSTED_BODY_WORDS = {"reddit": (100, 160), "discord": (50, 80)}


class GenerationInput(BaseModel):
    request_key: str = Field(min_length=1, max_length=140)
    messages_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    outline_id: str
    expected_revision_id: str | None
    input_revision_id: str | None


class HostedGenerationInput(GenerationInput):
    approved_routes: tuple[str, ...] = Field(min_length=1, max_length=2)
    public_safe: StrictBool = False


class _CanonicalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: str
    body: str
    claims: list[canonical.ClaimInput]


class _PlatformOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: str
    body: str
    is_thread: bool


def _result_request(
    platform: canonical.Platform, request: GenerationInput, prompt: dict, result: dict,
) -> canonical.RevisionInput:
    if platform == "canonical":
        output = _CanonicalOutput.model_validate(result)
        aliases = prompt["local_evidence_ids"]
        claims = [
            canonical.ClaimInput(text=claim.text, evidence_ids=[aliases[alias] for alias in claim.evidence_ids])
            for claim in output.claims
        ]
        is_thread = False
    else:
        output = _PlatformOutput.model_validate(normalize_model_thread_flag(platform, result))
        claims = []
        is_thread = output.is_thread
        limits = _HOSTED_BODY_WORDS.get(platform)
        if isinstance(request, HostedGenerationInput) and limits:
            minimum, maximum = limits
            if not minimum <= len(output.body.split()) <= maximum:
                raise canonical.StoryInputError(f"Generated {platform} drafts require {minimum}–{maximum} body words.")
    text = "\n".join([output.title, output.body, *(claim.text for claim in claims)])
    if sanitise_text(text)[0] != text or canonical._prompt_text(text, len(text)) != text:
        raise canonical.StoryInputError("Generated text requires redaction before it can be saved.")
    context = json.loads(prompt["messages"][1]["content"])
    if platform == "canonical":
        corpus = "\n".join(
            f"{item['timestamp']} {item['excerpt']}" for item in context["evidence"]
        )
        sources_by_id = {
            item["id"]: f"{item['timestamp']} {item['excerpt']}" for item in context["evidence"]
        }
        for claim in output.claims:
            supporting = "\n".join(sources_by_id[alias] for alias in claim.evidence_ids)
            if uncovered_details(claim.text, supporting):
                raise canonical.StoryInputError("A claim adds specifics absent from its cited evidence.")
    else:
        approved = context["canonical"]
        corpus = "\n".join([approved["title"], approved["body"], *approved["claims"]])
    if uncovered_details(text, corpus):
        raise canonical.StoryInputError("Generated text contains specifics absent from its source.")
    return canonical.RevisionInput(
        outline_id=request.outline_id,
        request_key=f"generation:{request.request_key}",
        expected_revision_id=request.expected_revision_id,
        input_revision_id=request.input_revision_id,
        title=output.title,
        body=output.body,
        claims=claims,
        is_thread=is_thread,
    )


def generate_offline(
    db_path: Path, project_id: str, series_id: str, episode_key: str,
    platform: canonical.Platform, request: GenerationInput, routes: list[SyntheticMockAdapter],
) -> dict[str, Any]:
    """Exercise ordered routing with injected synthetic responses and a bounded attempt count."""
    if not 1 <= len(routes) <= 4 or any(
        not isinstance(route, SyntheticMockAdapter) or route.is_external for route in routes
    ):
        raise canonical.StoryInputError("Offline generation requires one to four synthetic adapters.")
    return _generate(db_path, project_id, series_id, episode_key, platform, request, tuple(routes))


def _validate_outbound(prompt: dict) -> None:
    system, payload = (message["content"] for message in prompt["messages"])
    if len(system.encode("utf-8")) + len(payload.encode("utf-8")) > 16_384:
        raise canonical.StoryInputError("This pilot needs a smaller evidence preview.")
    values = [system, json.loads(payload)]
    while values:
        value = values.pop()
        if isinstance(value, dict):
            values.extend(value.keys())
            values.extend(value.values())
        elif isinstance(value, list):
            values.extend(value)
        elif isinstance(value, str) and sanitise_text(value)[0] != value:
            raise canonical.StoryInputError("The final generation payload requires redaction.")


def _generate(
    db_path: Path, project_id: str, series_id: str, episode_key: str,
    platform: canonical.Platform, request: GenerationInput, routes: tuple[AIProviderAdapter, ...],
) -> dict[str, Any]:
    request_hash = canonical._hash([
        episode_key, platform, request.model_dump(mode="json"),
        [(route.provider_name, route.model_name) for route in routes],
    ])
    key = (series_id, request.request_key)
    with db_session(db_path) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        canonical._outline_row(conn, project_id, series_id)
        existing = conn.execute(
            "SELECT * FROM story_generation_runs WHERE series_id = ? AND request_key = ?", key
        ).fetchone()
        if existing is not None:
            if existing["request_hash"] != request_hash:
                raise canonical.StoryConflict("Generation request key belongs to different inputs.")
            return _run_result(conn, key)
        prompt = canonical.preview_generation(db_path, project_id, series_id, episode_key, platform)
        if any(prompt[field] != getattr(request, field) for field in (
            "messages_sha256", "outline_id", "input_revision_id", "expected_revision_id"
        )):
            raise canonical.StoryConflict("The generation preview changed. Request a current preview.")
        conn.execute(
            """
            INSERT INTO story_generation_runs (
                series_id, request_key, request_hash, status, prompt_version, prompt_hash, started_at
            ) VALUES (?, ?, ?, 'running', ?, ?, ?)
            """,
            (*key, request_hash, prompt["prompt_version"], prompt["messages_sha256"], canonical._now()),
        )

    completed = False
    for number, route in enumerate(routes, start=1):
        duration_ms = None
        with db_session(db_path) as conn, conn:
            conn.execute(
                "INSERT INTO story_generation_attempts VALUES (?, ?, ?, ?, ?, 'started', NULL)",
                (*key, number, route.provider_name, route.model_name),
            )
        try:
            current = canonical.preview_generation(db_path, project_id, series_id, episode_key, platform)
            if current != prompt:
                raise canonical.StoryConflict("The generation inputs changed.")
            result = route.generate(*(message["content"] for message in prompt["messages"]))
            duration_ms = result.duration_ms
            revision = _result_request(platform, request, prompt, result.parsed_json)
            with db_session(db_path) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                saved = canonical._store_revision(conn, project_id, series_id, episode_key, platform, revision)
                _finish_attempt(conn, key, number, "accepted", duration_ms)
                conn.execute(
                    """
                    UPDATE story_generation_runs SET status = 'completed', revision_id = ?, finished_at = ?
                    WHERE series_id = ? AND request_key = ?
                    """,
                    (saved["revision_id"], canonical._now(), *key),
                )
            completed = True
            break
        except ProviderPaymentOrBillingError:
            outcome = "billing_blocked"
        except ProviderRateLimitError:
            outcome = "rate_limited"
        except ProviderTimeoutError:
            outcome = "timed_out"
        except ProviderConfigurationError:
            outcome = "configuration_error"
        except ProviderExecutionError:
            outcome = "provider_error"
        except (ValidationError, KeyError, canonical.StoryInputError):
            outcome = "invalid_output"
        except (canonical.StoryConflict, canonical.StoryNotFound):
            outcome = "inputs_changed"
        with db_session(db_path) as conn, conn:
            _finish_attempt(conn, key, number, outcome, duration_ms)
        if outcome == "inputs_changed":
            break

    with db_session(db_path) as conn, conn:
        if not completed:
            conn.execute(
                """
                UPDATE story_generation_runs SET status = 'failed', finished_at = ?
                WHERE series_id = ? AND request_key = ?
                """,
                (canonical._now(), *key),
            )
        return _run_result(conn, key)


def _finish_attempt(
    conn: sqlite3.Connection, key: tuple[str, str], number: int, outcome: str, duration_ms: int | None
) -> None:
    conn.execute(
        """
        UPDATE story_generation_attempts SET outcome = ?, duration_ms = ?
        WHERE series_id = ? AND request_key = ? AND attempt_number = ?
        """,
        (outcome, duration_ms, *key, number),
    )


def _run_result(conn: sqlite3.Connection, key: tuple[str, str]) -> dict:
    row = conn.execute(
        "SELECT status, revision_id, prompt_version, prompt_hash FROM story_generation_runs "
        "WHERE series_id = ? AND request_key = ?", key
    ).fetchone()
    attempts = conn.execute(
        "SELECT provider, model_name, outcome, duration_ms FROM story_generation_attempts "
        "WHERE series_id = ? AND request_key = ? ORDER BY attempt_number", key
    )
    return {**dict(row), "attempts": [dict(attempt) for attempt in attempts]}

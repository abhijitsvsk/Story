"""Durable consent, capacity reservations and retries for canonical generation."""

import json
from pathlib import Path
from time import time
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from story import canonical, generation
from story.ai_provider import (
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderPaymentOrBillingError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from story.db import db_session
from story.hosted_pilot import HostedPilot, TransientProviderError


_DAY = 86_400
_MINUTE = 60
_LEASE_SECONDS = 180
_MAX_CYCLES = 5
_MAX_JOB_AGE = 3 * _DAY
_MINUTE_TOKENS = 49_152
_DAY_TOKENS = 196_608
POLL_SECONDS = 5


class ConsentInput(BaseModel):
    approved_routes: tuple[str, ...] = Field(min_length=2, max_length=2)


def _project(conn, project: str, pilot: HostedPilot) -> None:
    if not pilot.allows(project) or not conn.execute(
        "SELECT 1 FROM projects WHERE project_id = ?", (project,),
    ).fetchone():
        raise canonical.StoryNotFound("Hosted generation is unavailable for this project.")


def _consent(conn, project: str):
    return conn.execute("SELECT * FROM story_hosted_consent WHERE project_id = ?", (project,)).fetchone()


def _granted(conn, project: str, pilot: HostedPilot, grant_id: str | None = None):
    consent = _consent(conn, project)
    if (consent and consent["granted"] and tuple(json.loads(consent["destinations"])) == pilot.destinations
            and (grant_id is None or consent["grant_id"] == grant_id)):
        return consent
    return None


def project_consent(db: Path, pilot: HostedPilot, project: str, grant: ConsentInput | bool | None = None) -> dict:
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _project(conn, project, pilot)
        if isinstance(grant, ConsentInput):
            if grant.approved_routes != pilot.destinations:
                raise canonical.StoryInputError("Approve the two named free destinations.")
            if not _granted(conn, project, pilot):
                conn.execute(
                    """INSERT INTO story_hosted_consent VALUES (?, ?, ?, 1, ?)
                       ON CONFLICT (project_id) DO UPDATE SET grant_id = excluded.grant_id,
                       destinations = excluded.destinations,
                       granted = excluded.granted, updated_at = excluded.updated_at""",
                    (project, uuid4().hex, json.dumps(pilot.destinations), time()),
                )
        elif grant is False:
            conn.execute("UPDATE story_hosted_consent SET granted = 0, updated_at = ? WHERE project_id = ?",
                         (time(), project))
            for row in conn.execute(
                """SELECT * FROM story_hosted_jobs WHERE project_id = ?
                   AND state IN ('queued', 'retry_scheduled', 'running')""",
                (project,),
            ).fetchall():
                _stop(conn, row, "consent_revoked")
        active = _granted(conn, project, pilot)
        return {"granted": bool(active), "destinations": pilot.destinations,
                "updated_at": active["updated_at"] if active else None}


def _prompt(db, project, series, episode, platform, request):
    prompt = canonical.preview_generation(db, project, series, episode, platform)
    if any(prompt[field] != getattr(request, field) for field in (
        "messages_sha256", "outline_id", "input_revision_id", "expected_revision_id"
    )):
        raise canonical.StoryConflict("The generation preview changed. Request a current preview.")
    generation._validate_outbound(prompt)
    return prompt


def submit(db: Path, pilot: HostedPilot, project: str, series: str, episode: str, platform: canonical.Platform,
           request: generation.HostedGenerationInput, *, defer: bool = False) -> dict:
    if request.approved_routes != pilot.destinations or not request.public_safe:
        raise canonical.StoryInputError("Approve both destinations and confirm the exact preview is safe to share.")
    key = (series, request.request_key)
    request_hash = canonical._hash([episode, platform, request.model_dump(mode="json")])
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _project(conn, project, pilot)
        canonical._outline_row(conn, project, series)
        existing = conn.execute(
            "SELECT request_hash FROM story_generation_runs WHERE series_id = ? AND request_key = ?", key,
        ).fetchone()
        if existing:
            if existing["request_hash"] != request_hash:
                raise canonical.StoryConflict("Generation request key belongs to different inputs.")
            return _result(conn, key)
        consent = _granted(conn, project, pilot)
        if not consent:
            raise canonical.StoryInputError("Enable hosted consent for this project before requesting generation.")
        prompt = _prompt(db, project, series, episode, platform, request)
        conn.execute(
            """INSERT INTO story_generation_runs (series_id, request_key, request_hash, status,
                   prompt_version, prompt_hash, started_at) VALUES (?, ?, ?, 'running', ?, ?, ?)""",
            (*key, request_hash, prompt["prompt_version"], prompt["messages_sha256"], canonical._now()),
        )
        now = time()
        conn.execute(
            """INSERT INTO story_hosted_jobs (series_id, request_key, project_id, episode_key, platform,
                   request_json, grant_id, state, created_at, due_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)""",
            (*key, project, episode, platform, request.model_dump_json(), consent["grant_id"], now, now),
        )
        if defer:
            return _result(conn, key)
    return work_one(db, pilot, key) or inspect(db, pilot, project, series, request.request_key)


def inspect(db: Path, pilot: HostedPilot, project: str, series: str, request_key: str) -> dict:
    with db_session(db) as conn:
        _project(conn, project, pilot)
        key = (series, request_key)
        if not conn.execute(
            "SELECT 1 FROM story_hosted_jobs WHERE series_id = ? AND request_key = ? AND project_id = ?",
            (*key, project),
        ).fetchone():
            raise canonical.StoryNotFound("Hosted generation run not found.")
        return _result(conn, key)


def _result(conn, key) -> dict:
    result = generation._run_result(conn, key)
    state = conn.execute(
        "SELECT state, due_at FROM story_hosted_jobs WHERE series_id = ? AND request_key = ?", key,
    ).fetchone()
    if state:
        result["status"] = state["state"]
        result["retry_at"] = state["due_at"] if state["state"] == "retry_scheduled" else None
    return result


def _key(job):
    return job["series_id"], job["request_key"]


def _stop(conn, job, outcome: str, revision_id: str | None = None) -> None:
    key = _key(job)
    conn.execute(
        """UPDATE story_hosted_jobs SET state = ?, due_at = NULL, lease_id = NULL, lease_until = NULL
           WHERE series_id = ? AND request_key = ?""", (outcome, *key),
    )
    conn.execute(
        """UPDATE story_generation_runs SET status = ?, revision_id = ?, finished_at = ?
           WHERE series_id = ? AND request_key = ?""",
        ("completed" if revision_id else "failed", revision_id, canonical._now(), *key),
    )
    conn.execute(
        """UPDATE story_generation_attempts SET outcome = 'interrupted'
           WHERE series_id = ? AND request_key = ? AND outcome = 'started'""", key,
    )
    if revision_id is None and outcome != "consent_revoked":
        from story.telegram import enqueue_project_update

        enqueue_project_update(conn, job["project_id"], "generation_failed", f"{key[0]}:{key[1]}")


def _claim(db, pilot, key):
    now = time()
    projects = ", ".join("?" for _ in pilot.project_ids)
    clause = "AND series_id = ? AND request_key = ?" if key else ""
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute(
            f"""SELECT * FROM story_hosted_jobs WHERE project_id IN ({projects}) {clause}
                AND ((state IN ('queued', 'retry_scheduled') AND due_at <= ?)
                  OR (state = 'running' AND lease_until <= ?))
                ORDER BY COALESCE(due_at, lease_until), created_at LIMIT 1""",
            (*pilot.project_ids, *(key or ()), now, now),
        ).fetchone()
        if not job:
            return None
        if job["cycles"] >= _MAX_CYCLES or now >= job["created_at"] + _MAX_JOB_AGE:
            _stop(conn, job, "retry_exhausted")
            return None
        lease = uuid4().hex
        conn.execute(
            """UPDATE story_hosted_jobs SET state = 'running', due_at = NULL,
                      lease_id = ?, lease_until = ? WHERE series_id = ? AND request_key = ?""",
            (lease, now + _LEASE_SECONDS, *_key(job)),
        )
        conn.execute(
            """UPDATE story_generation_attempts SET outcome = 'interrupted'
               WHERE series_id = ? AND request_key = ? AND outcome = 'started'""", _key(job),
        )
        return {**dict(job), "lease_id": lease}


def _owns(conn, job) -> bool:
    return bool(conn.execute(
        """SELECT 1 FROM story_hosted_jobs WHERE series_id = ? AND request_key = ?
           AND state = 'running' AND lease_id = ? AND lease_until > ?""",
        (*_key(job), job["lease_id"], time()),
    ).fetchone())


def _capacity(conn, route, now: float, tokens: int) -> tuple[str | None, float | None]:
    if not route.verified(now):
        return "verification_required", now + 300
    pause = conn.execute(
        "SELECT reason, retry_at FROM story_hosted_route_state WHERE provider = ? AND credential_fingerprint = ?",
        (route.provider_name, route.fingerprint),
    ).fetchone()
    if pause and (pause["retry_at"] is None or pause["retry_at"] > now):
        return pause["reason"], pause["retry_at"]
    waits = []
    for window, request_limit, token_limit in (
        (_MINUTE, 2, _MINUTE_TOKENS), (_DAY, route.daily_requests, _DAY_TOKENS),
    ):
        rows = list(conn.execute(
            """SELECT reserved_at, reserved_tokens FROM story_hosted_reservations
               WHERE provider = ? AND reserved_at > ? ORDER BY reserved_at""",
            (route.provider_name, now - window),
        ))
        used = sum(row["reserved_tokens"] for row in rows)
        excess_requests = len(rows) - request_limit + 1
        for row in rows:
            if excess_requests <= 0 and used + tokens <= token_limit:
                break
            waits.append(row["reserved_at"] + window)
            excess_requests -= 1
            used -= row["reserved_tokens"]
    return ("quota_wait", max(waits)) if waits else (None, None)


def quota_status(db: Path, pilot: HostedPilot, project: str) -> dict:
    now = time()
    with db_session(db) as conn:
        _project(conn, project, pilot)
        routes = []
        for destination, route in zip(pilot.destinations, pilot.routes, strict=True):
            counts = conn.execute(
                """SELECT count(*) AS requests, COALESCE(sum(reserved_tokens),0) AS reserved_tokens
                   FROM story_hosted_reservations WHERE provider = ? AND reserved_at > ?""",
                (route.provider_name, now - _DAY),
            ).fetchone()
            reason, due = _capacity(conn, route, now, 20_480 + route.max_output_tokens)
            routes.append({"destination": destination, **dict(counts), "daily_request_limit": route.daily_requests,
                           "blocked_by": reason, "retry_at": due})
        return {"routes": routes}


def _reserve(conn, job, pilot, route, prompt):
    if not _owns(conn, job):
        return None, "lease_lost", None
    if not _granted(conn, job["project_id"], pilot, job["grant_id"]):
        _stop(conn, job, "consent_revoked")
        return None, "consent_revoked", None
    now = time()
    tokens = sum(len(m["content"].encode("utf-8")) for m in prompt["messages"]) + 4096 + route.max_output_tokens
    reason, due = _capacity(conn, route, now, tokens)
    if reason:
        return None, reason, due
    key = _key(job)
    number = conn.execute(
        "SELECT COALESCE(MAX(attempt_number), 0) + 1 FROM story_generation_attempts WHERE series_id = ? AND request_key = ?",
        key,
    ).fetchone()[0]
    conn.execute("INSERT INTO story_hosted_reservations (provider, reserved_at, reserved_tokens) VALUES (?, ?, ?)",
                 (route.provider_name, now, tokens))
    conn.execute("INSERT INTO story_generation_attempts VALUES (?, ?, ?, ?, ?, 'started', NULL)",
                 (*key, number, route.provider_name, route.model_name))
    return number, None, None


def _record_pause(conn, route, outcome, due):
    if outcome not in ("billing_blocked", "configuration_error", "rate_limited"):
        return
    conn.execute(
        """INSERT INTO story_hosted_route_state VALUES (?, ?, ?, ?)
           ON CONFLICT(provider, credential_fingerprint) DO UPDATE SET
               reason = excluded.reason, retry_at = excluded.retry_at
           WHERE story_hosted_route_state.retry_at IS NOT NULL AND
               (excluded.retry_at IS NULL OR excluded.retry_at > story_hosted_route_state.retry_at)""",
        (route.provider_name, route.fingerprint, outcome, due),
    )


def work_one(db: Path, pilot: HostedPilot, key: tuple[str, str] | None = None) -> dict | None:
    job = _claim(db, pilot, key)
    if job is None:
        return None
    key = _key(job)
    project, episode, platform = job["project_id"], job["episode_key"], job["platform"]
    request = generation.HostedGenerationInput.model_validate_json(job["request_json"])
    waits = []
    terminal = "failed"
    attempted = False
    for route in pilot.routes:
        try:
            with db_session(db) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if not _owns(conn, job):
                    return _result(conn, key)
                prompt = _prompt(db, project, key[0], episode, platform, request)
                number, reason, due = _reserve(conn, job, pilot, route, prompt)
                if number is not None and not attempted:
                    conn.execute(
                        "UPDATE story_hosted_jobs SET cycles = cycles + 1 WHERE series_id = ? AND request_key = ?",
                        key,
                    )
                    job["cycles"] += 1
                    attempted = True
        except (canonical.StoryConflict, canonical.StoryNotFound, canonical.StoryInputError):
            terminal = "inputs_changed"
            break
        if number is None:
            if reason in {"lease_lost", "consent_revoked"}:
                break
            if due is not None:
                waits.append(due)
            continue
        duration, due = None, None
        try:
            response = route.generate(*(m["content"] for m in prompt["messages"]))
            duration = response.duration_ms
            revision = generation._result_request(platform, request, prompt, response.parsed_json)
            with db_session(db) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if not _owns(conn, job):
                    return _result(conn, key)
                if not _granted(conn, project, pilot, job["grant_id"]):
                    _stop(conn, job, "consent_revoked")
                    return _result(conn, key)
                _prompt(db, project, key[0], episode, platform, request)
                saved = canonical._store_revision(conn, project, key[0], episode, platform, revision)
                generation._finish_attempt(conn, key, number, "accepted", duration)
                _stop(conn, job, "completed", saved["revision_id"])
                return _result(conn, key)
        except ProviderPaymentOrBillingError:
            outcome = "billing_blocked"
        except ProviderConfigurationError:
            outcome = "configuration_error" if route.verified(time()) else "verification_required"
            if outcome == "verification_required":
                due = time() + 300
        except ProviderRateLimitError as error:
            outcome, due = "rate_limited", time() + getattr(error, "retry_seconds", 60)
        except (TransientProviderError, ProviderTimeoutError):
            outcome, due = "temporarily_unavailable", time() + 30
        except ProviderExecutionError:
            outcome = "provider_error"
        except (ValidationError, KeyError, canonical.StoryInputError):
            outcome = "invalid_output"
        except (canonical.StoryConflict, canonical.StoryNotFound):
            outcome = terminal = "inputs_changed"
        with db_session(db) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            _record_pause(conn, route, outcome, due)
            if not _owns(conn, job):
                return _result(conn, key)
            generation._finish_attempt(conn, key, number, outcome, duration)
        if due is not None:
            waits.append(due)
        if terminal == "inputs_changed":
            break
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if _owns(conn, job):
            if terminal == "failed" and waits:
                due = max(min(waits), time() + 30 * 2 ** max(0, job["cycles"] - 1))
                if job["cycles"] < _MAX_CYCLES and due < job["created_at"] + _MAX_JOB_AGE:
                    conn.execute(
                        """UPDATE story_hosted_jobs SET state = 'retry_scheduled', due_at = ?,
                                  lease_id = NULL, lease_until = NULL WHERE series_id = ? AND request_key = ?""",
                        (due, *key),
                    )
                else:
                    _stop(conn, job, "retry_exhausted")
            else:
                _stop(conn, job, terminal)
        return _result(conn, key)

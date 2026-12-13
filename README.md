# Story

[![CI](https://github.com/abhijitsvsk/Story/actions/workflows/ci.yml/badge.svg)](https://github.com/abhijitsvsk/Story/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Evidence-backed project storytelling from Project Conversation Vault (`pka`) exports.**

Story is a local-first and self-hostable FastAPI application that imports validated `pka` conversation archives, preserves source provenance in SQLite or PostgreSQL, reconstructs chronological project timelines, and supports human-reviewed canonical episodes and platform-specific adaptations for **X**, **Reddit**, and **Discord**.

---

## Workflow

```mermaid
flowchart LR
    A[PKA Export<br/>Directory or ZIP] --> B[Validator & Importer<br/>full · scoped · delta]
    B --> C[SQLite / PostgreSQL<br/>Source Provenance & Archives]
    C --> D[Deterministic Analysis<br/>& Outline Suggestions]
    D --> E[Canonical Episode Revisions<br/>Evidence-Bound Claims]
    E --> F[Platform Variants<br/>X · Reddit · Discord]
    F --> G[Human Review<br/>Web UI or Telegram Bot]
    G --> H[Approved Copy Export<br/>& Publication Receipts]
```

---

## Key Capabilities

- **Provenance-Safe Ingestion (`full`, `scoped`, `delta`)** — Validates `manifest.json`, session hierarchies, JSONL event integrity, and SHA-256 digests atomically; archives superseded or withdrawn conversations so historical evidence remains inspectable.
- **Deterministic Analysis & Outline Reconstruction** — Classifies events conservatively, groups development episodes, orders evidence by normalized UTC timestamps, separates recorded stages from observed outcomes (`TESTED`, `VERIFIED`, `IMPLEMENTED`, `DEPLOYED`, `RELEASED`), and surfaces missing links, date gaps, and duplicate reports.
- **Immutable Canonical & Platform Revisions** — Tracks versioned outlines, stable episode keys, hash-bound human approvals, unified diffs, automatic `stale` status propagation when upstream outlines/sources/predecessors change, and manual publication receipts.
- **Opt-In Free Hosted Generation Pilot** — Supports consent-gated generation over verified zero-cost routes (`openrouter:meta/muse-ember-1.1:free` with automatic failover to `gemini:gemini-3.6-flash`), strict JSON schemas, 16 KiB outbound payload caps, pre-send secret redaction, token-grounding checks, and SQLite/PostgreSQL quota reservations.
- **Hosted Staging, Durable Jobs & Telegram Review** — Includes single-owner HTTPS authentication (Neon Auth Email OTP or PBKDF2-SHA256 passphrase), strict ZIP upload staging, PostgreSQL + TLS parity with SQLite cutover, scheduled background ticks (Cloudflare Workers cron), and private Telegram review callbacks.

---

## Quickstart (Local)

Requires **Python 3.11+**.

```powershell
git clone https://github.com/abhijitsvsk/Story.git
cd Story
pip install -r requirements.txt
```

Import a validated PKA content export and launch the local server (bound strictly to `127.0.0.1` by default):

```powershell
python -m story import "path/to/project-export"
python -m story serve
```

- **Web UI:** `http://127.0.0.1:8000`
- **OpenAPI / Swagger Docs:** `http://127.0.0.1:8000/docs`

### Authoring a Story Series

1. Open a project and select **Story Series**.
2. Click **Suggest from imported history** (optionally filter by inclusive UTC `Start date` / `End date`) to review chronological evidence, stage/outcome separation, and unresolved links before saving the outline.
3. Author or generate **Canonical** episode revisions with evidence-backed claims, then approve an exact revision hash to unlock **X**, **Reddit**, and **Discord** variants.
4. Use **Review later history** after incremental imports to append new episodes while retaining existing episode keys, prior approvals, and publication receipts.
5. Export verified approved copy and record manual publication metadata.

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `python -m story serve [--host 127.0.0.1] [--port 8000] [--db path]` | Start the local Story web server (loopback-only without hosted auth). |
| `python -m story import <export_dir> [--db path]` | Validate and import a PKA export directory containing `manifest.json`. |
| `python -m story work [--watch] [--db path]` | Process due local analysis jobs once or continuously. |
| `python -m story hash-password` | Generate a PBKDF2-SHA256 passphrase hash for hosted single-owner mode. |
| `python -m story copy-to-postgres <source.db>` | Snapshot a local SQLite database into an empty PostgreSQL workspace. |
| `python -m story register-telegram-webhook` | Register `/telegram/webhook` with the configured Telegram Bot API secret. |

---

## Manifest Import Scopes

Story validates and persists three PKA export modes:

- **`full`** *(default)* — Complete project snapshot; omitted sessions are marked withdrawn from the active timeline while archived snapshots remain preserved.
- **`scoped`** — Imports a selected session subset while preserving omitted sessions (selected child sessions may reference parents already stored in the project).
- **`delta`** — Adds or replaces modified sessions using `base_manifest_sha256` from the latest accepted import, with complete session event files for updated sessions.

---

## Hosted Staging & Free-Tier Generation

### Local Free-Tier Pilot (Optional)

To opt a project into Story's free hosted generation pilot locally:

1. Copy [`.env.example`](.env.example) to `.env` and configure `STORY_HOSTED_PROJECTS`, `OPENROUTER_API_KEY`, `STORY_GEMINI_FREE_API_KEY`, `STORY_GEMINI_FREE_MODEL`, and `STORY_GEMINI_FREE_VERIFIED_UNTIL`. Select `gemini-4-hydrogen` or `gemini-3.6-flash` after checking that the exact model has a free text allowance on the key's billing-disabled project. Set the verification deadline to an ISO 8601 timestamp with a timezone, at most 24 hours after verification. The default model for existing configurations is `gemini-3.6-flash`.
2. Restart `python -m story serve`, open **Story Series**, and grant project consent for both providers.
3. Open **Preview hosted request** for an episode/platform, verify the sanitized outbound payload (`public_safe`), and submit generation. On deployments with a scheduled worker, **Queue for the next scheduled run** stores the request for that worker. Quota reservations and retry cooldowns persist in SQLite/PostgreSQL (`2 req/min`, up to `6 req/day` per provider by default). Changing models requires renewed project consent. Revoking consent halts queued retries and discards in-flight responses.

### Hosted Staging (PostgreSQL, Cloudflare Cron & Telegram)

See [`deploy/README.md`](deploy/README.md) for the full staging guide covering:
- **PostgreSQL + TLS** (`STORY_DATABASE_URL`, optional `STORY_DATABASE_SCHEMA`, and `copy-to-postgres` cutover)
- **Single-Owner Auth** via Neon Auth Email OTP or `STORY_OWNER_PASSWORD_HASH` with `__Host-story-session` cookies and `Origin` checks
- **Scheduled Background Worker** via `POST /internal/jobs/tick` (`STORY_WORKER_TOKEN`) and [`deploy/scheduler/`](deploy/scheduler/wrangler.jsonc)
- **Private Telegram Review** pairing, per-project notification/preview consent, and hash-bound approve/reject/change callbacks

---

## Project Structure

<details>
<summary>Expand repository layout</summary>

```text
Story/
├── .github/workflows/ci.yml      # GitHub Actions CI (SQLite + PostgreSQL suites)
├── deploy/
│   ├── README.md                 # Hosted staging, worker, and Telegram guide
│   └── scheduler/                # Cloudflare Worker cron trigger for /internal/jobs/tick
├── scripts/                      # Offline/controlled serial-model comparison scripts
├── static/                       # Frontend assets (story_series.js, style.css)
├── story/
│   ├── __main__.py               # CLI entrypoint (serve, import, work, cutover, telegram)
│   ├── access.py                 # Single-owner session auth (Neon Auth OTP & PBKDF2)
│   ├── ai_provider.py            # Provider adapter protocol and synthetic/model adapters
│   ├── analysis.py               # Fingerprinted deterministic project analysis
│   ├── analysis_jobs.py          # Lease-based background analysis queue and schedules
│   ├── api.py                    # FastAPI app factory, auth middleware, UI & JSON routes
│   ├── benchmark.py              # Controlled benchmark evaluator and runner
│   ├── benchmark_dataset.py      # Synthetic benchmark scenarios and candidate registry
│   ├── candidates.py             # Heuristic story candidate discovery and linking
│   ├── canonical.py              # Immutable outlines, revisions, reviews, and publications
│   ├── canonical_api.py          # /api/projects/{project_id}/series routes
│   ├── classifier.py             # Conservative PKA event classifier & secret redaction
│   ├── config.py                 # Environment settings and cloud readiness summary
│   ├── cutover.py                # Read-only SQLite snapshot to PostgreSQL copier
│   ├── db.py                     # Versioned schema (v14) and SQLite/PostgreSQL dispatcher
│   ├── drafts.py                 # Legacy candidate-linked draft and review service
│   ├── episodes.py               # Deterministic development episode reconstruction
│   ├── generation.py             # Grounded canonical/platform generation orchestrator
│   ├── hosted_jobs.py            # Consent, quota reservations, and retry worker
│   ├── hosted_pilot.py           # OpenRouter (Meta) & Gemini free-tier transports
│   ├── importer.py               # PKA manifest/JSONL validator and transactional importer
│   ├── models.py                 # Import diagnostics and structured result types
│   ├── outline_suggestions.py    # UTC chronology & narrative outline proposer
│   ├── postgres.py               # psycopg2 connection wrapper with advisory locks
│   ├── privacy.py                # Outbound payload builder and sanitizer
│   ├── repository.py             # Read/query data-access layer
│   ├── telegram.py               # Pairing, consent, webhook handler, and durable outbox
│   ├── templates/                # Jinja2 HTML templates
│   ├── upload.py                 # Bounded ZIP archive validator and staging importer
│   └── validators.py             # Platform format, thread, and grounding validators
├── tests/                        # Automated pytest suite (offline + PostgreSQL)
├── Dockerfile                    # Non-root container image running Uvicorn
├── LICENSE                       # MIT License
├── pyproject.toml                # Package metadata and pytest configuration
└── requirements.txt              # Runtime and test dependencies
```

</details>

---

## Testing

Run the offline test suite (all tests except the live PostgreSQL integration tests):

```powershell
python -m pytest -v --ignore=tests/test_postgres.py
```

To include the PostgreSQL integration suite, set `STORY_TEST_POSTGRES_DSN` to a disposable loopback PostgreSQL instance (`127.0.0.1` or `localhost`):

```powershell
$env:STORY_TEST_POSTGRES_DSN = "postgresql://postgres:postgres@127.0.0.1:5432/postgres"
python -m pytest -v
```

---

## Known Limitations

- **Manual Publishing Primary:** Story exports approved copy and tracks manual publication receipts; direct platform publishing connectors are not implemented.
- **Strict Export Validation:** Partial or incomplete exports (`export_status != "COMPLETE"` or sessions with errors) are rejected by default.
- **Conservative Provenance:** Assistant claims and ambiguous/generic transcript events are preserved and displayed as unverified records rather than promoted to verified facts.

---

## License

Released under the [MIT License](LICENSE).

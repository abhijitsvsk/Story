# Story

Local-first foundation for importing Project Conversation Vault (`pka`) content exports, preserving source evidence in SQLite, and exploring project conversations and timelines.

## Installation

Python 3.11+ is required.

```powershell
cd Story
pip install -r requirements.txt
```

## Starting Story

Start the local web server. The unauthenticated server accepts loopback binds only and defaults to `127.0.0.1`.

```powershell
python -m story serve
```

Then open: `http://127.0.0.1:8000`

## Importing a PKA Export

Via CLI:

```powershell
python -m story import "path/to/project-export"
```

Or via the web UI on `http://127.0.0.1:8000` using the **Import PKA Content Export** form.

Story accepts three manifest import scopes. All included sessions must pass the ordinary PKA validation checks.

- `"import_scope": "full"` represents the complete project. Omitted sessions are withdrawn from the active timeline. Existing manifests without a scope use this behavior.
- `"import_scope": "scoped"` imports selected sessions and preserves omitted sessions. A selected child may refer to a parent already in the same project.
- `"import_scope": "delta"` adds or replaces the included sessions and preserves omissions. Supply `base_manifest_sha256` from the latest accepted import. Each included session contains its complete event file, including any corrected or appended events.

Story stores replaced and withdrawn source rows in the local database for historical review. Include the database in project backups.

## Local canonical story API

The existing FastAPI documentation at `http://127.0.0.1:8000/docs` lists the story series operations under **story series**. They use the same local server as the dashboard.

Open a project and select **Story Series** to suggest and review an outline, edit episodes and platform drafts, approve exact revisions and see previously recorded publications.

Use the **Reviewed outline** form to set the objective, order episodes and select their evidence. Add each canonical claim and select its supporting evidence before saving a revision. Approve the exact canonical revision to unlock its platform drafts. **Show approved copy** exports what was approved, and **Record a manual publication** records what you actually posted.

After importing later work, open the existing series and select **Review later history**. It keeps the saved episodes and proposes later episodes with separate evidence. Existing or mixed evidence can be reviewed and assigned in the editor. Check the change list before saving the new outline. **Changed outline evidence** shows what was saved beside the latest imported record. Prior publications remain visible. The revision checks flag approvals affected by a changed premise or source.

**Suggest from imported history** proposes episode boundaries from recorded work and decisions. The evidence review shows the source IDs, dates, action stage and recorded outcome. Story can group nearby activity from a linked child conversation and flag results whose preceding action is uncertain. A release receipt still needs review. Edit the proposal before saving it.

For the same review data over HTTP, use `POST /api/projects/{project_id}/series/suggest-outline?include_review=true`. The response contains the editable `outline` and a separate `review` with chronological evidence, verbatim repeated reports linked to their sources, and unresolved links. The route without the query parameter returns the outline directly.

Use the optional **Start date** and **End date** fields for long histories, or add `from_date=YYYY-MM-DD` and `through_date=YYYY-MM-DD` to the request. Both UTC dates are inclusive. The scope review reports later episodes omitted by the 100-episode limit and undated evidence excluded by the date range. The checkpoint comes from the latest selected dated evidence when available.

1. Create a series under `/api/projects/{project_id}/series` with the latest accepted manifest hash, a timezone-aware checkpoint and an ordered, reviewed outline. Assign stable episode keys and select project evidence IDs for each episode.
2. Save each canonical revision with its selected claims and the prior episode's current approved revision ID. The introduction has no predecessor. Use a unique request key and provide the expected current revision ID, or null for the first revision.
3. Review the exact revision and content hash. Save and approve X, Reddit and Discord variants against the approved canonical revision. The export operation returns the exact current approved variant.
4. Use revision inspection for the previous text diff, and outline inspection for the source evidence as recorded at the time. A corrected source or changed upstream premise can make an earlier draft stale while keeping its recorded approval.

The generation preview builds the exact prompt for a selected episode and platform. The default local server supports manual authoring and review.

### Free hosted generation

Story uses Meta Muse Ember 1.1 through OpenRouter, pinned to Meta with zero input, output and request price caps. The independent backup is Gemini 3.6 Flash through Google's Developer API. Keep the Gemini key on a verified **Free tier project with billing disabled**. Story's account check relies on the operator's verification and expires, so use a dedicated key and verify the project again before renewing the setting. Use the same SQLite database for every local worker or server that shares those provider accounts.

1. In `.env`, set `STORY_HOSTED_PROJECTS` to the eligible, comma-separated Story project IDs. Set `OPENROUTER_API_KEY`, `STORY_GEMINI_FREE_API_KEY`, and `STORY_GEMINI_FREE_VERIFIED_UNTIL` to an ISO 8601 timestamp with timezone, at most 24 hours after verification. Leave hosted settings unset to use Story locally.
2. Restart with `python -m story serve` on localhost. In **Story Series**, allow both providers for the project. Open **Preview hosted request** for the step you want to generate. Approve only the exact preview you are willing to share with either provider. Unpaid Gemini requires material without confidential, sensitive or personal information. [Google's unpaid-service terms](https://aistudio.google.com/docs/terms#data-use-unpaid)
3. Generate. If capacity returns, the running Story server retries from the saved inputs. Use **Show remaining capacity** to see reservations and cooldowns. Revoke project consent to stop queued retries and discard responses that are still in flight. Review the saved draft as usual.

Story reserves each outbound attempt in SQLite before sending it. The shared budget allows two requests per rolling minute and six per rolling day per provider by default, with conservative token reservations. A timed-out call still counts. Story respects a reported retry window, limits retries to five dispatch cycles in three days, and pauses billing or credential failures for the affected key. Completed requests replay with the same revision. Legacy candidate drafting and editing provide local generation. Use **Story Series** for hosted generation.

API clients can grant or revoke consent at `/api/projects/{project_id}/series/hosted-consent`, and inspect reservations with `GET .../hosted-quota`. Post the preview's `messages_sha256`, `outline_id`, `expected_revision_id` and `input_revision_id` to `.../{series_id}/episodes/{episode_key}/generate/{platform}` with a unique `request_key`, the preview's `hosted_routes` list as `approved_routes`, and `public_safe: true` only after review. Poll `.../{series_id}/generation-runs/{request_key}` for the status and next retry.

## Local background analysis

Use `PUT /api/projects/{project_id}/analysis-schedule` to enable an interval for source analysis. For example, `{"enabled": true, "interval_seconds": 900}` makes the project eligible for analysis every 15 minutes. The next worker tick queues at most one job per accepted import and analysis configuration. Repeated ticks reuse that job. Set `enabled` to `false` to stop future scheduled jobs.

Run `python -m story work --watch` to process scheduled analysis while your computer is running. It uses the same SQLite database as the web server. Press Ctrl+C to stop it. Run `python -m story work` for a single tick or to invoke it from your local scheduler. Project APIs can inspect the schedule and inspect or cancel an individual queued job. The worker analyzes already imported data locally.

## Local Database Location

By default, Story stores its SQLite database at:

- `data/story.db`

Override with `STORY_DB_PATH` or `--db <path>`.

## Project Structure

- `story/config.py` — Runtime configuration (`127.0.0.1`, default DB path)
- `story/db.py` — Versioned SQLite schema (`schema_migrations`, `projects`, `import_runs`, `conversations`, `conversation_events`, `session_artifacts`)
- `story/importer.py` — Pre-import PKA validator and transactional importer
- `story/repository.py` — Read/query data-access layer
- `story/api.py` — FastAPI JSON API and Jinja2 HTML UI routes
- `story/extensions.py` — Protocol interfaces for future analysis, story extraction, and AI provider adapters
- `story/templates/` & `static/` — Minimal HTML templates and CSS
- `tests/` — Automated pytest suite using isolated temporary databases

## Testing

```powershell
python -m pytest -v
```

## Known Limitations

- The local workflow uses SQLite and one local author. Follow the [hosted staging guide](deploy/README.md) for owner sign-in, PostgreSQL, the scheduled worker, and private Telegram review.
- Use approved copy for manual publishing. Platform delivery connectors are pending separate authorization and verification.
- Validation rejects partial/incomplete exports (`export_status != "COMPLETE"` or sessions with errors) by default.
- Assistant claims and ambiguous/generic events are displayed as raw unverified transcript records.

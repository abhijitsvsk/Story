"""Project-scoped HTTP entry points for the local canonical workflow."""

from datetime import date

from fastapi import APIRouter, Request

from story import canonical, generation, hosted_jobs
from story.db import Database
from story.outline_suggestions import suggest_outline

router = APIRouter(prefix="/api/projects/{project_id}/series", tags=["story series"])


def _db(request: Request) -> Database:
    return request.app.state.db_path


@router.get("")
def list_series(project_id: str, request: Request) -> dict:
    return {"series": canonical.list_series(_db(request), project_id)}


@router.post("", status_code=201)
def create_series(project_id: str, request: Request, body: canonical.OutlineInput) -> dict:
    return canonical.save_outline(_db(request), project_id, body)


@router.post("/suggest-outline")
def propose_outline(
    project_id: str, request: Request, include_review: bool = False,
    from_date: date | None = None, through_date: date | None = None,
) -> dict:
    return suggest_outline(
        _db(request), project_id, include_review=include_review, from_date=from_date, through_date=through_date,
    )


def _hosted(request: Request):
    pilot = request.app.state.hosted_pilot
    if pilot is None:
        raise canonical.StoryNotFound("Hosted generation is unavailable for this project.")
    return pilot


@router.get("/hosted-consent")
def read_hosted_consent(project_id: str, request: Request) -> dict:
    return hosted_jobs.project_consent(_db(request), _hosted(request), project_id)


@router.put("/hosted-consent")
def grant_hosted_consent(project_id: str, request: Request, body: hosted_jobs.ConsentInput) -> dict:
    return hosted_jobs.project_consent(_db(request), _hosted(request), project_id, body)


@router.delete("/hosted-consent")
def revoke_hosted_consent(project_id: str, request: Request) -> dict:
    return hosted_jobs.project_consent(_db(request), _hosted(request), project_id, False)


@router.get("/hosted-quota")
def hosted_quota(project_id: str, request: Request) -> dict:
    return hosted_jobs.quota_status(_db(request), _hosted(request), project_id)


@router.get("/{series_id}")
def get_series(project_id: str, series_id: str, request: Request) -> dict:
    return canonical.get_series(_db(request), project_id, series_id)


@router.post("/{series_id}/outline", status_code=201)
def update_outline(project_id: str, series_id: str, request: Request, body: canonical.OutlineUpdate) -> dict:
    return canonical.save_outline(_db(request), project_id, body, series_id=series_id)


@router.get("/{series_id}/outlines/{outline_id}")
def get_outline(project_id: str, series_id: str, outline_id: str, request: Request) -> dict:
    return canonical.get_outline(_db(request), project_id, series_id, outline_id)


@router.post("/{series_id}/episodes/{episode_key}/revisions/{platform}")
def save_revision(
    project_id: str, series_id: str, episode_key: str, platform: canonical.Platform,
    request: Request, body: canonical.RevisionInput,
) -> dict:
    return canonical.save_revision(_db(request), project_id, series_id, episode_key, platform, body)


@router.get("/{series_id}/episodes/{episode_key}/generation-preview/{platform}")
def preview_generation(
    project_id: str, series_id: str, episode_key: str, platform: canonical.Platform, request: Request
) -> dict:
    preview = canonical.preview_generation(_db(request), project_id, series_id, episode_key, platform)
    pilot = request.app.state.hosted_pilot
    if pilot and pilot.allows(project_id):
        preview["hosted_routes"] = pilot.destinations
    return preview


@router.post("/{series_id}/episodes/{episode_key}/generate/{platform}")
def generate_hosted_draft(
    project_id: str, series_id: str, episode_key: str, platform: canonical.Platform,
    request: Request, body: generation.HostedGenerationInput, defer: bool = False,
) -> dict:
    pilot = _hosted(request)
    if defer and not request.app.state.scheduled_worker_enabled:
        raise canonical.StoryInputError("Set up a scheduled worker before queuing this draft for it.")
    return hosted_jobs.submit(_db(request), pilot, project_id, series_id, episode_key, platform, body, defer=defer)


@router.get("/{series_id}/generation-runs/{request_key}")
def hosted_run(project_id: str, series_id: str, request_key: str, request: Request) -> dict:
    return hosted_jobs.inspect(_db(request), _hosted(request), project_id, series_id, request_key)


@router.get("/{series_id}/revisions/{revision_id}")
def inspect_revision(project_id: str, series_id: str, revision_id: str, request: Request) -> dict:
    return canonical.inspect_revision(_db(request), project_id, series_id, revision_id)


@router.post("/{series_id}/revisions/{revision_id}/review")
def review_revision(
    project_id: str, series_id: str, revision_id: str, request: Request, body: canonical.ReviewInput,
) -> dict:
    return canonical.review_revision(
        _db(request), project_id, series_id, revision_id, body, actor=getattr(request.state, "story_actor", "local-author"),
    )


@router.get("/{series_id}/revisions/{revision_id}/export")
def export_revision(project_id: str, series_id: str, revision_id: str, request: Request) -> dict:
    return canonical.inspect_revision(_db(request), project_id, series_id, revision_id, export=True)


@router.post("/{series_id}/revisions/{revision_id}/publication", status_code=201)
def record_publication(
    project_id: str, series_id: str, revision_id: str, request: Request, body: canonical.PublicationInput
) -> dict:
    return canonical.record_publication(
        _db(request), project_id, series_id, revision_id, body, actor=getattr(request.state, "story_actor", "local-author"),
    )


@router.get("/{series_id}/publications")
def list_publications(project_id: str, series_id: str, request: Request) -> dict:
    return {"publications": canonical.list_publications(_db(request), project_id, series_id)}

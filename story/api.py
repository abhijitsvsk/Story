"""FastAPI backend and HTML UI routes for Story."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from story import canonical, hosted_jobs, telegram as telegram_review
from story.access import COOKIE_NAME, OWNER_ACTOR, SESSION_SECONDS, OwnerAccess, local_destination
from story.ai_provider import ProviderConfigurationError, ProviderExecutionError
from story.analysis import run_project_analysis
from story.analysis_jobs import cancel_job, enqueue_analysis, inspect_job, inspect_schedule, set_schedule, work_one
from story.canonical import StoryConflict, StoryInputError, StoryNotFound
from story.canonical_api import router as canonical_router
from story.classifier import ALGORITHM_VERSION
from story.config import STATIC_DIR, TEMPLATES_DIR, get_cloud_readiness, get_settings
from story.db import Database, PostgresDatabase, init_db
from story.drafts import (
    CandidateEligibilityError,
    DraftConflictError,
    generate_draft,
    get_draft_detail,
    list_project_drafts,
    review_draft,
    revise_draft,
)
from story.episodes import DEFAULT_GAP_THRESHOLD_SECONDS
from story.hosted_pilot import HostedPilot
from story.importer import import_pka_export
from story.privacy import ExternalConsentError, build_sanitised_payload
from story.upload import InvalidExportZip, MAX_UPLOAD_BYTES, import_uploaded_export
from story.repository import (
    get_analysis_summary,
    get_candidate_detail,
    get_conversation,
    get_conversation_events,
    get_episode_detail,
    get_project,
    get_project_timeline,
    list_conversations,
    list_import_runs,
    list_projects,
    list_story_candidates,
    set_project_storytelling_mode,
)


class ImportRequest(BaseModel):
    export_path: str


class TelegramConsentRequest(BaseModel):
    preview: bool


class AnalyzeRequest(BaseModel):
    gap_threshold_seconds: int = DEFAULT_GAP_THRESHOLD_SECONDS
    force: bool = False


class AnalysisJobRequest(BaseModel):
    request_key: str = Field(min_length=1, max_length=160)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gap_threshold_seconds: int = Field(default=DEFAULT_GAP_THRESHOLD_SECONDS, ge=1)


class AnalysisScheduleRequest(BaseModel):
    enabled: bool
    interval_seconds: int = Field(ge=60, le=604800)
    gap_threshold_seconds: int = Field(default=DEFAULT_GAP_THRESHOLD_SECONDS, ge=1)


class PayloadPreviewRequest(BaseModel):
    platform: str = "x"
    style_instructions: str = ""
    style_samples: list[str] = []


class GenerateDraftRequest(BaseModel):
    platform: str = "x"
    provider: str = "synthetic_mock"
    model_name: str | None = None
    style_instructions: str = ""
    style_samples: list[str] = []
    explicit_warning_ack: bool = False
    external_consent_granted: bool = False
    is_thread: bool = False


class ReviseDraftRequest(BaseModel):
    edited_title: str | None = None
    edited_body: str | None = None
    style_instructions: str = ""
    style_samples: list[str] = []
    regenerate_with_ai: bool = False
    provider: str = "synthetic_mock"
    model_name: str | None = None
    external_consent_granted: bool = False
    is_thread: bool = False


class ReviewDraftRequest(BaseModel):
    decision: str
    expected_content_hash: str
    notes: str = ""


class ModeUpdateRequest(BaseModel):
    mode: str


def _pretty_json(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False)


def create_app(
    db_path: Database | None = None, *, hosted_pilot: HostedPilot | None = None, access: OwnerAccess | None = None,
    initialize: bool = True, worker_token: str | None = None, telegram: telegram_review.TelegramBot | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    active_db = db_path or get_settings().db_path
    if worker_token is not None and (not access or len(worker_token) < 32 or not worker_token.isascii()):
        raise ValueError("A remote Story worker requires hosted access and a distinct secret of at least 32 ASCII characters.")
    if telegram and not access:
        raise ValueError("Telegram review requires authenticated hosted Story access.")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not initialize:
            await asyncio.to_thread(init_db, active_db)

        async def retry_pending():
            while True:
                try:
                    await asyncio.to_thread(hosted_jobs.work_one, active_db, hosted_pilot)
                except Exception:
                    logging.getLogger(__name__).exception("Hosted retry worker failed.")
                await asyncio.sleep(hosted_jobs.POLL_SECONDS)

        task = asyncio.create_task(retry_pending()) if hosted_pilot and not access else None
        try:
            yield
        finally:
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="Story", version="0.1.0", lifespan=lifespan)
    app.state.db_path = active_db
    app.state.hosted_pilot = hosted_pilot
    app.state.telegram_enabled = telegram is not None
    app.state.scheduled_worker_enabled = worker_token is not None

    if initialize:
        init_db(active_db)
    app.include_router(canonical_router)

    @app.exception_handler(StoryNotFound)
    async def story_not_found(_request: Request, exc: StoryNotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(StoryConflict)
    async def story_conflict(_request: Request, exc: StoryConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(StoryInputError)
    async def story_invalid_input(_request: Request, exc: StoryInputError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.autoescape = True
    templates.env.filters["pretty_json"] = _pretty_json

    def _db() -> Database:
        return app.state.db_path

    if access:
        @app.middleware("http")
        async def require_owner(request: Request, call_next):
            path = request.url.path
            if worker_token and path == "/internal/jobs/tick" and request.method == "POST":
                supplied = request.headers.get("authorization", "").encode("utf-8")
                if not hmac.compare_digest(supplied, f"Bearer {worker_token}".encode("ascii")):
                    return JSONResponse({"detail": "Worker authentication required."}, status_code=401)
                return await call_next(request)
            if telegram and path == "/telegram/webhook" and request.method == "POST":
                supplied = request.headers.get("x-telegram-bot-api-secret-token", "").encode("utf-8")
                if not hmac.compare_digest(supplied, telegram.secret.encode("ascii")):
                    return JSONResponse({"detail": "Telegram webhook authentication required."}, status_code=401)
                return await call_next(request)
            if request.method not in {"GET", "HEAD", "OPTIONS"} and request.headers.get("origin") != access.origin:
                return JSONResponse({"detail": "The request must come from the Story site."}, status_code=403)
            if path not in {"/api/health", "/sign-in", "/static/style.css"}:
                token = request.cookies.get(COOKIE_NAME, "")
                if not await run_in_threadpool(access.session_active, active_db, token):
                    if path.startswith("/api/"):
                        return JSONResponse({"detail": "Sign in to Story first."}, status_code=401)
                    next_path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
                    return RedirectResponse(url="/sign-in?" + urlencode({"next": next_path}), status_code=303)
                request.state.story_actor = OWNER_ACTOR
            if path in {"/import-zip", "/api/import-zip"} and request.method == "POST":
                length = request.headers.get("content-length", "")
                if not length.isdigit() or int(length) > MAX_UPLOAD_BYTES + 64 * 1024:
                    return JSONResponse({"detail": "Upload a ZIP of at most 32 MiB."}, status_code=413)
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

        def sign_in_page(request: Request, next_path: str, status: int = 200, error: str = "", *,
                         email: str = "", code_sent: bool = False, enter_code: bool = False) -> HTMLResponse:
            return templates.TemplateResponse(
                request=request, name="sign_in.html", status_code=status,
                context={"next_path": local_destination(next_path), "error": error, "neon_auth": bool(access.neon_auth),
                         "email": email[:254], "code_sent": code_sent, "enter_code": enter_code or code_sent},
            )

        @app.get("/sign-in", response_class=HTMLResponse, include_in_schema=False)
        def ui_sign_in(request: Request, next: str = "/") -> HTMLResponse:
            return sign_in_page(request, next)

        @app.post("/sign-in", response_class=HTMLResponse, include_in_schema=False)
        def ui_start_session(request: Request, next: str = Form("/"), email: str = Form(""),
                             password: str = Form(""), otp: str = Form(""), action: str = Form("")):
            availability = {429: "Try again in a few minutes.", 503: "Neon Auth is temporarily unavailable. Try again shortly."}
            if access.neon_auth and action == "send-code":
                status = access.send_owner_code(active_db, email)
                error = "" if status == 200 else availability.get(status, "Couldn't send a sign-in code.")
                return sign_in_page(request, next, status, error, email=email, code_sent=status == 200)
            token, status = access.start_session(active_db, otp if access.neon_auth else password, email=email)
            if not token:
                error = availability.get(status, "That code didn’t work. Check it or request a new one."
                                         if access.neon_auth else "That passphrase did not match.")
                return sign_in_page(request, next, status, error, email=email, enter_code=bool(access.neon_auth and email))
            response = RedirectResponse(url=local_destination(next), status_code=303)
            response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SECONDS, secure=True, httponly=True, samesite="lax")
            return response

        @app.post("/sign-out", include_in_schema=False)
        def ui_end_session(request: Request) -> RedirectResponse:
            access.end_session(active_db, request.cookies[COOKIE_NAME])
            response = RedirectResponse(url="/sign-in", status_code=303)
            response.delete_cookie(COOKIE_NAME, secure=True, httponly=True, samesite="lax")
            return response

        @app.post("/api/import-zip")
        def api_import_zip(archive: UploadFile = File(...)) -> JSONResponse:
            try:
                result = import_uploaded_export(active_db, archive.file)
            except InvalidExportZip as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 400
            return JSONResponse(status_code=code, content=result.to_dict())

        @app.post("/import-zip", response_class=HTMLResponse)
        def ui_import_zip(request: Request, archive: UploadFile = File(...)) -> HTMLResponse:
            try:
                result = import_uploaded_export(active_db, archive.file)
            except InvalidExportZip as error:
                return render_dashboard(request, status_code=400, import_error=str(error))
            code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 400
            return render_dashboard(request, status_code=code, import_result=result.to_dict())

        app.add_middleware(TrustedHostMiddleware, allowed_hosts=[access.host], www_redirect=False)
    elif hosted_pilot:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"], www_redirect=False)

    if worker_token:
        @app.post("/internal/jobs/tick", include_in_schema=False)
        def worker_tick() -> JSONResponse:
            analysis = work_one(active_db)
            generation = hosted_jobs.work_one(active_db, hosted_pilot) if hosted_pilot else None
            notification = telegram_review.work_one(active_db, telegram, access.origin) if telegram and access else None
            return JSONResponse({
                "analysis": analysis["status"] if analysis else None,
                "generation": generation["status"] if generation else None,
                "telegram": notification,
            }, headers={"Cache-Control": "no-store"})

    if telegram and access:
        @app.post("/telegram/webhook", include_in_schema=False)
        async def telegram_webhook(request: Request) -> JSONResponse:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > 64 * 1024:
                    raise HTTPException(status_code=413, detail="Telegram update is too large.")
                body.extend(chunk)
            try:
                update = json.loads(body)
            except (ValueError, UnicodeDecodeError) as error:
                raise HTTPException(status_code=400, detail="Invalid Telegram update.") from error
            if not isinstance(update, dict):
                raise HTTPException(status_code=400, detail="Invalid Telegram update.")
            return JSONResponse(await run_in_threadpool(telegram_review.handle_update, active_db, update))

        def telegram_page(request: Request, code: str = "") -> HTMLResponse:
            return templates.TemplateResponse(request=request, name="telegram_settings.html", context={
                "state": telegram_review.settings(active_db), "projects": list_projects(active_db),
                "username": telegram.username, "code": code,
            })

        @app.get("/telegram", response_class=HTMLResponse)
        def ui_telegram(request: Request) -> HTMLResponse:
            return telegram_page(request)

        @app.post("/telegram/pair", response_class=HTMLResponse)
        def ui_telegram_pair(request: Request) -> HTMLResponse:
            return telegram_page(request, telegram_review.create_pairing(active_db))

        @app.post("/telegram/unlink")
        def ui_telegram_unlink() -> RedirectResponse:
            telegram_review.unlink(active_db)
            return RedirectResponse(url="/telegram", status_code=303)

        @app.post("/telegram/consent")
        def ui_telegram_consent(project_id: str = Form(...), mode: str = Form(...)) -> RedirectResponse:
            if mode not in {"off", "notify", "preview"}:
                raise HTTPException(status_code=400, detail="Choose a supported Telegram permission.")
            telegram_review.consent(active_db, project_id, None if mode == "off" else mode == "preview")
            return RedirectResponse(url="/telegram", status_code=303)

        @app.post("/api/telegram/pair")
        def api_telegram_pair() -> dict:
            return {"code": telegram_review.create_pairing(active_db), "username": telegram.username}

        @app.put("/api/projects/{project_id}/telegram-consent")
        def api_telegram_consent(project_id: str, body: TelegramConsentRequest) -> dict:
            telegram_review.consent(active_db, project_id, body.preview)
            return {"preview": body.preview}

        @app.delete("/api/projects/{project_id}/telegram-consent")
        def api_revoke_telegram(project_id: str) -> dict:
            telegram_review.consent(active_db, project_id, None)
            return {"revoked": True}

    # --- JSON API ---

    @app.get("/api/health")
    def api_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/cloud-readiness")
    def api_cloud_readiness() -> dict[str, Any]:
        readiness = get_cloud_readiness()
        postgres = isinstance(_db(), PostgresDatabase)
        readiness.update(
            storage="postgresql" if postgres else "sqlite", sqlite_db_configured=not postgres,
            owner_authentication=access is not None, scheduled_worker=worker_token is not None,
            telegram_review=telegram is not None,
        )
        readiness["hosted_generation_enabled"] = hosted_pilot is not None
        if hosted_pilot:
            primary, backup = hosted_pilot.routes
            readiness.update(primary_provider=primary.provider_name, primary_model=primary.model_name,
                             backup_provider=backup.provider_name, backup_model=backup.model_name)
        return readiness

    @app.get("/api/projects")
    def api_list_projects() -> dict[str, Any]:
        return {"projects": list_projects(_db())}

    @app.post("/api/import")
    def api_import_project(payload: ImportRequest) -> JSONResponse:
        if access:
            raise HTTPException(status_code=403, detail="Server directory imports are available on the local Story instance only.")
        export_dir = Path(payload.export_path.strip())
        result = import_pka_export(_db(), export_dir)
        status_code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 400
        return JSONResponse(status_code=status_code, content=result.to_dict())

    @app.get("/api/projects/{project_id}")
    def api_get_project(project_id: str) -> dict[str, Any]:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return {
            "project": project,
            "conversations": list_conversations(_db(), project_id),
            "import_runs": list_import_runs(_db(), project_id=project_id, limit=10),
        }

    @app.get("/api/conversations/{conversation_id}")
    def api_get_conversation(conversation_id: str) -> dict[str, Any]:
        conv = get_conversation(_db(), conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        return {"conversation": conv}

    @app.get("/api/conversations/{conversation_id}/events")
    def api_get_conversation_events(
        conversation_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        conv = get_conversation(_db(), conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        return get_conversation_events(_db(), conversation_id, page=page, page_size=page_size)

    @app.post("/api/projects/{project_id}/analyze")
    def api_analyze_project(
        project_id: str,
        payload: AnalyzeRequest | None = None,
    ) -> JSONResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        req = payload or AnalyzeRequest()
        result = run_project_analysis(
            _db(),
            project_id,
            gap_threshold_seconds=max(1, req.gap_threshold_seconds),
            force=req.force,
        )
        status_code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 500
        return JSONResponse(status_code=status_code, content=result.to_dict())

    @app.post("/api/projects/{project_id}/analysis-jobs", status_code=202)
    def api_enqueue_analysis(project_id: str, req: AnalysisJobRequest) -> dict:
        return enqueue_analysis(
            _db(), project_id, req.request_key, req.manifest_sha256, req.gap_threshold_seconds,
        )

    @app.get("/api/projects/{project_id}/analysis-jobs/{job_id}")
    def api_inspect_analysis_job(project_id: str, job_id: str) -> dict:
        return inspect_job(_db(), project_id, job_id)

    @app.post("/api/projects/{project_id}/analysis-jobs/{job_id}/cancel")
    def api_cancel_analysis_job(project_id: str, job_id: str) -> dict:
        return cancel_job(_db(), project_id, job_id)

    @app.get("/api/projects/{project_id}/analysis-schedule")
    def api_inspect_analysis_schedule(project_id: str) -> dict:
        return {"schedule": inspect_schedule(_db(), project_id)}

    @app.put("/api/projects/{project_id}/analysis-schedule")
    def api_set_analysis_schedule(project_id: str, req: AnalysisScheduleRequest) -> dict:
        return {"schedule": set_schedule(
            _db(), project_id, enabled=req.enabled, interval_seconds=req.interval_seconds,
            gap_threshold_seconds=req.gap_threshold_seconds,
        )}

    @app.post("/api/projects/{project_id}/mode")
    def api_set_project_mode(project_id: str, payload: ModeUpdateRequest) -> dict[str, Any]:
        try:
            updated = set_project_storytelling_mode(_db(), project_id, payload.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return {"project": updated}

    @app.get("/api/projects/{project_id}/analysis")
    def api_get_project_analysis(project_id: str) -> dict[str, Any]:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return {
            "project": project,
            "algorithm_version": ALGORITHM_VERSION,
            "summary": get_analysis_summary(_db(), project_id),
        }

    @app.get("/api/projects/{project_id}/timeline")
    def api_get_project_timeline(
        project_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return get_project_timeline(_db(), project_id, page=page, page_size=page_size)

    @app.get("/api/projects/{project_id}/candidates")
    def api_list_story_candidates(
        project_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
        candidate_type: str | None = Query(None),
        claim_status: str | None = Query(None),
    ) -> dict[str, Any]:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return list_story_candidates(
            _db(),
            project_id,
            page=page,
            page_size=page_size,
            candidate_type=candidate_type,
            claim_status=claim_status,
        )

    @app.get("/api/candidates/{candidate_id}")
    def api_get_candidate(candidate_id: str) -> dict[str, Any]:
        cand = get_candidate_detail(_db(), candidate_id)
        if cand is None:
            raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found.")
        return {"candidate": cand}

    @app.get("/api/episodes/{episode_id}")
    def api_get_episode(
        episode_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> dict[str, Any]:
        ep = get_episode_detail(_db(), episode_id, page=page, page_size=page_size)
        if ep is None:
            raise HTTPException(status_code=404, detail=f"Episode '{episode_id}' not found.")
        return {"episode": ep}

    # --- HTML UI ---

    def render_dashboard(
        request: Request, *, status_code: int = 200, import_result: dict | None = None,
        export_path_value: str = "", import_error: str = "",
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            status_code=status_code,
            context={
                "projects": list_projects(_db()),
                "import_runs": list_import_runs(_db(), limit=10),
                "import_result": import_result,
                "export_path_value": export_path_value,
                "import_error": import_error,
            },
        )

    @app.get("/", response_class=HTMLResponse)
    def ui_dashboard(request: Request) -> HTMLResponse:
        return render_dashboard(request)

    @app.post("/import", response_class=HTMLResponse)
    def ui_import_project(request: Request, export_path: str = Form(...)) -> HTMLResponse:
        if access:
            raise HTTPException(status_code=403, detail="Server directory imports are available on the local Story instance only.")
        cleaned = export_path.strip()
        result = import_pka_export(_db(), Path(cleaned))
        status_code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 400
        return render_dashboard(request, status_code=status_code, import_result=result.to_dict(), export_path_value=cleaned)

    @app.get("/projects/{project_id}", response_class=HTMLResponse)
    def ui_project_explorer(request: Request, project_id: str) -> HTMLResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        conversations = list_conversations(_db(), project_id)
        by_id = {c["conversation_id"]: c for c in conversations}
        return templates.TemplateResponse(
            request=request,
            name="project.html",
            context={
                "project": project,
                "conversations": conversations,
                "conversations_by_id": by_id,
                "import_runs": list_import_runs(_db(), project_id=project_id, limit=10),
            },
        )

    @app.get("/projects/{project_id}/series", response_class=HTMLResponse)
    def ui_story_series(
        request: Request, project_id: str, series_id: str | None = None, episode_key: str | None = None,
    ) -> HTMLResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        hosted_consent = (
            hosted_jobs.project_consent(_db(), hosted_pilot, project_id)
            if hosted_pilot and hosted_pilot.allows(project_id) else None
        )
        summaries = canonical.list_series(_db(), project_id)
        state = canonical.get_series(_db(), project_id, series_id, include_source_changes=True) if series_id else None
        selected = None
        streams = {}
        predecessor = None
        has_predecessor = False
        outline_input = None
        if state is not None:
            outline_input = {key: state["outline"][key] for key in (
                "objective", "checkpoint", "gaps", "episodes", "manifest_sha256",
            )}
            outline_input["expected_outline_id"] = state["outline_id"]
            episodes = state["outline"]["episodes"]
            selected = next((episode for episode in episodes if episode["key"] == episode_key), episodes[0])
            for revision in state["revisions"]:
                if revision["episode_key"] == selected["key"]:
                    streams[revision["platform"]] = revision
            index = episodes.index(selected)
            has_predecessor = index > 0
            if index:
                previous_key = episodes[index - 1]["key"]
                predecessor = next((
                    revision for revision in reversed(state["revisions"])
                    if revision["episode_key"] == previous_key and revision["platform"] == "canonical"
                ), None)
        return templates.TemplateResponse(
            request=request, name="story_series.html",
            context={
                "project": project, "series_list": summaries, "state": state, "selected": selected,
                "predecessor": predecessor, "has_predecessor": has_predecessor,
                "streams": streams, "outline_input": outline_input,
                "outline_evidence_labels": {
                    event_id: source["source_reference"]
                    for event_id, source in state["outline"]["evidence"].items()
                } if state else {},
                "hosted_consent": hosted_consent,
                "scheduled_worker_enabled": app.state.scheduled_worker_enabled,
                "publications": canonical.list_publications(_db(), project_id, series_id) if series_id else [],
            },
        )

    @app.get("/conversations/{conversation_id}", response_class=HTMLResponse)
    def ui_conversation_timeline(
        request: Request,
        conversation_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> HTMLResponse:
        conv = get_conversation(_db(), conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
        timeline = get_conversation_events(_db(), conversation_id, page=page, page_size=page_size)
        return templates.TemplateResponse(
            request=request,
            name="conversation.html",
            context={
                "conversation": conv,
                "timeline": timeline,
            },
        )

    @app.get("/projects/{project_id}/analysis", response_class=HTMLResponse)
    def ui_project_analysis(
        request: Request,
        project_id: str,
        timeline_page: int = Query(1, ge=1),
        candidate_page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=1, le=100),
    ) -> HTMLResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        summary = get_analysis_summary(_db(), project_id)
        timeline = get_project_timeline(_db(), project_id, page=timeline_page, page_size=page_size)
        candidates = list_story_candidates(_db(), project_id, page=candidate_page, page_size=page_size)
        return templates.TemplateResponse(
            request=request,
            name="analysis.html",
            context={
                "project": project,
                "algorithm_version": ALGORITHM_VERSION,
                "default_gap_seconds": DEFAULT_GAP_THRESHOLD_SECONDS,
                "summary": summary,
                "timeline": timeline,
                "candidates": candidates,
                "analysis_result": None,
            },
        )

    @app.post("/projects/{project_id}/analyze", response_class=HTMLResponse)
    def ui_run_project_analysis(
        request: Request,
        project_id: str,
        gap_threshold_seconds: int = Form(DEFAULT_GAP_THRESHOLD_SECONDS),
        force: str | None = Form(None),
    ) -> HTMLResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        result = run_project_analysis(
            _db(),
            project_id,
            gap_threshold_seconds=max(1, gap_threshold_seconds),
            force=bool(force),
        )
        summary = get_analysis_summary(_db(), project_id)
        timeline = get_project_timeline(_db(), project_id, page=1, page_size=25)
        candidates = list_story_candidates(_db(), project_id, page=1, page_size=25)
        status_code = 200 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 500
        return templates.TemplateResponse(
            request=request,
            name="analysis.html",
            context={
                "project": project,
                "algorithm_version": ALGORITHM_VERSION,
                "default_gap_seconds": DEFAULT_GAP_THRESHOLD_SECONDS,
                "summary": summary,
                "timeline": timeline,
                "candidates": candidates,
                "analysis_result": result.to_dict(),
            },
            status_code=status_code,
        )

    @app.post("/projects/{project_id}/mode")
    def ui_set_project_mode(
        project_id: str,
        mode: str = Form(...),
        next_url: str = Form(""),
    ) -> RedirectResponse:
        try:
            updated = set_project_storytelling_mode(_db(), project_id, mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        target = next_url if next_url.startswith(f"/projects/{project_id}") else f"/projects/{project_id}"
        return RedirectResponse(url=target, status_code=303)

    @app.get("/candidates/{candidate_id}", response_class=HTMLResponse)
    def ui_candidate_detail(request: Request, candidate_id: str) -> HTMLResponse:
        cand = get_candidate_detail(_db(), candidate_id)
        if cand is None:
            raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found.")
        return templates.TemplateResponse(
            request=request,
            name="candidate.html",
            context={"candidate": cand},
        )

    @app.get("/episodes/{episode_id}", response_class=HTMLResponse)
    def ui_episode_detail(
        request: Request,
        episode_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
    ) -> HTMLResponse:
        ep = get_episode_detail(_db(), episode_id, page=page, page_size=page_size)
        if ep is None:
            raise HTTPException(status_code=404, detail=f"Episode '{episode_id}' not found.")
        return templates.TemplateResponse(
            request=request,
            name="episode.html",
            context={"episode": ep},
        )

    # --- Phase 6: Draft Generation, Versioning & Review API ---

    @app.get("/api/projects/{project_id}/drafts")
    def api_list_project_drafts(project_id: str) -> dict[str, Any]:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return {"project_id": project_id, "drafts": list_project_drafts(_db(), project_id)}

    @app.post("/api/candidates/{candidate_id}/preview-payload")
    def api_preview_payload(candidate_id: str, payload_req: PayloadPreviewRequest) -> dict[str, Any]:
        try:
            preview = build_sanitised_payload(
                _db(),
                candidate_id,
                platform=payload_req.platform,
                style_instructions=payload_req.style_instructions,
                style_samples=payload_req.style_samples,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return preview.to_dict()

    @app.post("/api/candidates/{candidate_id}/generate-draft")
    def api_generate_draft(candidate_id: str, req: GenerateDraftRequest) -> dict[str, Any]:
        try:
            draft = generate_draft(
                _db(),
                candidate_id,
                platform=req.platform,
                provider=req.provider,
                model_name=req.model_name,
                style_instructions=req.style_instructions,
                style_samples=req.style_samples,
                explicit_warning_ack=req.explicit_warning_ack,
                external_consent_granted=req.external_consent_granted,
                is_thread=req.is_thread,
            )
        except ExternalConsentError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (CandidateEligibilityError, ProviderConfigurationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderExecutionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"draft": draft}

    @app.get("/api/drafts/{draft_id}")
    def api_get_draft(draft_id: str) -> dict[str, Any]:
        draft = get_draft_detail(_db(), draft_id)
        if draft is None:
            raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found.")
        return {"draft": draft}

    @app.post("/api/drafts/{draft_id}/revise")
    def api_revise_draft(draft_id: str, req: ReviseDraftRequest) -> dict[str, Any]:
        try:
            draft = revise_draft(
                _db(),
                draft_id,
                edited_title=req.edited_title,
                edited_body=req.edited_body,
                style_instructions=req.style_instructions,
                style_samples=req.style_samples,
                regenerate_with_ai=req.regenerate_with_ai,
                provider=req.provider,
                model_name=req.model_name,
                external_consent_granted=req.external_consent_granted,
                is_thread=req.is_thread,
            )
        except ExternalConsentError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ProviderConfigurationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProviderExecutionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"draft": draft}

    @app.post("/api/drafts/{draft_id}/review")
    def api_review_draft(draft_id: str, req: ReviewDraftRequest) -> dict[str, Any]:
        try:
            draft = review_draft(
                _db(),
                draft_id,
                decision=req.decision,
                expected_content_hash=req.expected_content_hash,
                notes=req.notes,
            )
        except DraftConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"draft": draft}

    # --- Phase 6: Drafts & Review UI ---

    @app.get("/projects/{project_id}/drafts", response_class=HTMLResponse)
    def ui_project_drafts(
        request: Request,
        project_id: str,
        candidate_id: str = Query(""),
        platform: str = Query("x"),
        page: int = Query(1, ge=1),
    ) -> HTMLResponse:
        project = get_project(_db(), project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        candidates = list_story_candidates(_db(), project_id, page=page, page_size=25)
        drafts = list_project_drafts(_db(), project_id)
        preview = None
        preview_error = None
        if candidate_id:
            try:
                preview = build_sanitised_payload(_db(), candidate_id, platform=platform).to_dict()
            except ValueError as exc:
                preview_error = str(exc)
        return templates.TemplateResponse(
            request=request,
            name="drafts.html",
            context={
                "project": project,
                "candidates": candidates,
                "drafts": drafts,
                "selected_candidate_id": candidate_id,
                "selected_platform": platform,
                "preview": preview,
                "error_message": preview_error,
            },
        )

    @app.post("/projects/{project_id}/drafts/generate", response_class=HTMLResponse)
    def ui_generate_draft(
        request: Request,
        project_id: str,
        candidate_id: str = Form(...),
        platform: str = Form("x"),
        provider: str = Form("synthetic_mock"),
        style_instructions: str = Form(""),
        explicit_warning_ack: str | None = Form(None),
        external_consent_granted: str | None = Form(None),
    ) -> Any:
        try:
            draft = generate_draft(
                _db(),
                candidate_id,
                platform=platform,
                provider=provider,
                style_instructions=style_instructions,
                explicit_warning_ack=bool(explicit_warning_ack),
                external_consent_granted=bool(external_consent_granted),
            )
            return RedirectResponse(url=f"/drafts/{draft['draft_id']}", status_code=303)
        except (CandidateEligibilityError, ExternalConsentError, ProviderConfigurationError, ProviderExecutionError, ValueError) as exc:
            project = get_project(_db(), project_id)
            if project is None:
                raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
            candidates = list_story_candidates(_db(), project_id, page=1, page_size=25)
            drafts = list_project_drafts(_db(), project_id)
            preview = None
            try:
                preview = build_sanitised_payload(_db(), candidate_id, platform=platform, style_instructions=style_instructions).to_dict()
            except ValueError:
                pass
            return templates.TemplateResponse(
                request=request,
                name="drafts.html",
                context={
                    "project": project,
                    "candidates": candidates,
                    "drafts": drafts,
                    "selected_candidate_id": candidate_id,
                    "selected_platform": platform,
                    "preview": preview,
                    "error_message": str(exc),
                },
                status_code=400,
            )

    @app.get("/drafts/{draft_id}", response_class=HTMLResponse)
    def ui_draft_detail(request: Request, draft_id: str) -> HTMLResponse:
        draft = get_draft_detail(_db(), draft_id)
        if draft is None:
            raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found.")
        return templates.TemplateResponse(
            request=request,
            name="draft_detail.html",
            context={"draft": draft, "error_message": None},
        )

    @app.post("/drafts/{draft_id}/revise", response_class=HTMLResponse)
    def ui_revise_draft(
        request: Request,
        draft_id: str,
        edited_title: str = Form(""),
        edited_body: str = Form(""),
        style_instructions: str = Form(""),
        regenerate_with_ai: str | None = Form(None),
        provider: str = Form("synthetic_mock"),
        external_consent_granted: str | None = Form(None),
    ) -> Any:
        try:
            revise_draft(
                _db(),
                draft_id,
                edited_title=edited_title,
                edited_body=edited_body,
                style_instructions=style_instructions,
                regenerate_with_ai=bool(regenerate_with_ai),
                provider=provider,
                external_consent_granted=bool(external_consent_granted),
            )
            return RedirectResponse(url=f"/drafts/{draft_id}", status_code=303)
        except (ExternalConsentError, ProviderConfigurationError, ProviderExecutionError, ValueError) as exc:
            draft = get_draft_detail(_db(), draft_id)
            if draft is None:
                raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found.")
            return templates.TemplateResponse(
                request=request,
                name="draft_detail.html",
                context={"draft": draft, "error_message": str(exc)},
                status_code=400,
            )

    @app.post("/drafts/{draft_id}/review", response_class=HTMLResponse)
    def ui_review_draft(
        request: Request,
        draft_id: str,
        decision: str = Form(...),
        expected_content_hash: str = Form(...),
        notes: str = Form(""),
    ) -> Any:
        try:
            review_draft(
                _db(),
                draft_id,
                decision=decision,
                expected_content_hash=expected_content_hash,
                notes=notes,
            )
            return RedirectResponse(url=f"/drafts/{draft_id}", status_code=303)
        except (DraftConflictError, ValueError) as exc:
            draft = get_draft_detail(_db(), draft_id)
            if draft is None:
                raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found.")
            return templates.TemplateResponse(
                request=request,
                name="draft_detail.html",
                context={"draft": draft, "error_message": str(exc)},
                status_code=409 if isinstance(exc, DraftConflictError) else 400,
            )

    return app


def create_runtime_app() -> FastAPI:
    settings = get_settings()
    access = OwnerAccess.from_environment()
    if access:
        if not settings.database_url:
            raise RuntimeError("Hosted Story requires STORY_DATABASE_URL for durable PostgreSQL storage.")
        database = PostgresDatabase(settings.database_url, schema=os.environ.get("STORY_DATABASE_SCHEMA", "public"))
        worker_token = os.environ.get("STORY_WORKER_TOKEN") or None
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        telegram = None
        if token:
            if not worker_token:
                raise RuntimeError("Configure a remote worker tick before enabling Telegram delivery.")
            telegram = telegram_review.TelegramBot(
                token, os.environ.get("TELEGRAM_WEBHOOK_SECRET", ""), os.environ.get("TELEGRAM_BOT_USERNAME", ""),
            )
        return create_app(
            database, access=access, initialize=False,
            worker_token=worker_token, hosted_pilot=HostedPilot.from_environment(), telegram=telegram,
        )
    if settings.host not in {"localhost", "127.0.0.1"}:
        raise RuntimeError("Set STORY_PUBLIC_ORIGIN and configure Neon Auth or an owner password before starting Hosted Story.")
    local = create_app(settings.db_path, initialize=False)
    local.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"], www_redirect=False)
    return local


app = create_runtime_app()

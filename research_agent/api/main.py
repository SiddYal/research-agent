"""HTTP API.

GET  /models                   models the server can use
GET  /examples                 public example reports (no sign-in)
GET  /examples/{slug}          one example report with its scores
POST /research                 submit a question            -> 202 {job_id, status}
GET  /research                 your recent jobs
GET  /research/{id}            status, plan, timeline, metrics
GET  /research/{id}/events     live progress and the report as it is written (server-sent events)
POST /research/{id}/approve    approve / edit / reject the plan, or a low-confidence report
POST /research/{id}/resume     retry a failed job from its last checkpoint
POST /research/{id}/followup   research a follow-up question and edit the report
GET  /research/{id}/report     the report (Markdown, or JSON with sources & claims)
GET  /health
/connectors, /uploads, /tokens your own data to research, and API tokens (api/connections.py)
/mcp                           this agent as an MCP server (api/mcp_server.py)

Every /research route needs a signed-in user (see api/auth.py) and only ever sees that user's
jobs: someone else's job id gets 404, the same as one that doesn't exist.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from limits import parse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.sessions import SessionMiddleware

from research_agent import __version__
from research_agent.api.auth import AuthUser, current_user
from research_agent.api.auth import router as auth_router
from research_agent.api.connections import router as connections_router
from research_agent.api.mcp_server import build as build_mcp
from research_agent.config import get_settings
from research_agent.connectors.base import ConnectorError
from research_agent.db import init_db
from research_agent.logging import configure_logging, get_logger
from research_agent.service import ACTIVE, InvalidJobState, JobNotFound, ResearchService

log = get_logger(__name__)
settings = get_settings()
STATIC = Path(__file__).parent / "static"
EVENTS_MAX_S = 600  # then the browser reconnects, which checks the sign-in again
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def rate_limit_key(request: Request) -> str:
    """Signed-in users are limited per account; everyone else per IP."""
    user_id = request.session.get("user_id") if "session" in request.scope else None
    return f"user:{user_id}" if user_id is not None else get_remote_address(request)


limiter = Limiter(key_func=rate_limit_key)
CurrentUser = Annotated[AuthUser, Depends(current_user)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level, settings.log_json)
    if settings.resolved_auth_mode == "github" and not (settings.github_client_id and settings.github_client_secret):
        # Refuse to start rather than run a hosted server with sign-in silently broken.
        raise RuntimeError("AUTH_MODE=github needs GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET")
    if settings.resolved_auth_mode == "github" and not settings.session_secret:
        log.warning("session_secret_unset", note="sessions end whenever the server restarts")
    init_db()
    if getattr(app.state, "service", None) is None:  # tests inject one with fake deps
        app.state.service = ResearchService(settings)
    recovered = app.state.service.recover_inflight()
    log.info(
        "api_started",
        version=__version__,
        provider=settings.provider,
        model=settings.model,
        recovered_jobs=len(recovered),
    )
    app.state.mcp = build_mcp(lambda: app.state.service, _job_or_404, _check_spend, _check_mcp_rate)
    async with app.state.mcp.lifespan():
        yield
    app.state.service.pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Autonomous Research Agent", version=__version__, lifespan=lifespan)
app.state.limiter = limiter
app.include_router(auth_router)
app.include_router(connections_router)


async def _mcp(scope, receive, send):
    await app.state.mcp(scope, receive, send)  # built at startup, once per run


app.mount("/mcp", _mcp)


@app.exception_handler(RateLimitExceeded)
async def _rate_limited(request: Request, exc: RateLimitExceeded):
    return JSONResponse({"detail": f"rate limit exceeded ({exc.detail}); try again shortly"}, status_code=429)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled_error", path=request.url.path)
        response = JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
    response.headers["x-request-id"] = request_id
    if request.url.path != "/health":
        log.info("http_request", method=request.method, path=request.url.path, status=response.status_code)
    return response


@app.middleware("http")
async def reject_cross_site_writes(request: Request, call_next):
    """CSRF defense in depth. The session cookie is SameSite=Lax, so browsers don't send it on
    cross-site POSTs; on top of that, a write must come from this site's own pages (Origin, when
    sent, names this host) and API writes must be JSON, which a plain HTML form can't send."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        content_type = request.headers.get("content-type", "")
        if request.url.path.startswith("/research") and not content_type.startswith("application/json"):
            return JSONResponse({"detail": "send JSON (Content-Type: application/json)"}, status_code=415)
    return await call_next(request)


# Outermost, so every route and the rate limiter can read the session. The cookie holds only
# the user id, signed; Lax keeps it off cross-site POSTs; https_only when served over HTTPS.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret or secrets.token_urlsafe(32),
    session_cookie="ra_session",
    max_age=14 * 24 * 3600,
    same_site="lax",
    https_only=settings.secure_cookies,
)


def service(request: Request) -> ResearchService:
    return request.app.state.service


class ResearchRequest(BaseModel):
    question: str = Field(min_length=10, max_length=500)
    auto_approve: bool = False
    model: str | None = Field(default=None, description="An id from GET /models; omit for the default")
    connectors: list[str] = Field(default=[], max_length=10, description="Ids from GET /connectors to research too")
    uploads: list[str] = Field(default=[], max_length=10, description="Ids from GET /uploads to research too")
    drive_files: list[Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{10,100}$")]] = Field(
        default=[], max_length=10, description="Ids from GET /connectors/gdrive/files to research too"
    )


class FollowUpRequest(BaseModel):
    question: str = Field(min_length=10, max_length=500)


class ApprovalRequest(BaseModel):
    approved: bool = True
    plan: dict | None = Field(default=None, description="Optionally, an edited plan to use instead")
    report: str | None = Field(default=None, description="Review only: an edited report to accept instead")


def _job_or_404(svc: ResearchService, job_id: str, user: AuthUser) -> dict:
    """The job, if it's this user's. Someone else's job gets the same 404 as a missing one, so
    job ids reveal nothing. Checked before anything reads the job's saved workflow state."""
    try:
        if user.owns(svc.get_job_row(job_id).user_id):
            return svc.get_job(job_id)
    except JobNotFound:
        pass
    raise HTTPException(404, "job not found")


def _check_spend(svc: ResearchService, user: AuthUser) -> None:
    if svc.spent_today() >= settings.daily_cost_cap_usd:
        raise HTTPException(429, "the demo's daily spend cap has been reached; please try again tomorrow")
    if not user.local and svc.spent_today(user.id) >= settings.user_daily_cost_cap_usd:
        cap = settings.user_daily_cost_cap_usd
        raise HTTPException(429, f"you've reached your daily limit of ${cap:.2f}; please try again tomorrow")


def _check_mcp_rate(user: AuthUser) -> None:
    """The web API's submission rate limit, for research started over MCP."""
    if not limiter.limiter.hit(parse(settings.rate_limit), f"user:{user.id}", "mcp"):
        raise HTTPException(429, f"rate limit exceeded ({settings.rate_limit}); try again shortly")


@app.post("/research", status_code=202)
@limiter.limit(settings.rate_limit)
def submit_research(request: Request, body: ResearchRequest, user: CurrentUser):
    svc = service(request)
    if body.model is not None and body.model not in {m.id for m in svc.models}:
        raise HTTPException(422, f"unknown model {body.model!r}; see GET /models")
    _check_spend(svc, user)
    try:
        svc.connectors.check(user.id, body.connectors, body.uploads, body.drive_files)
    except ConnectorError as e:
        raise HTTPException(422, str(e)) from None
    job_id = svc.create_job(
        body.question,
        body.auto_approve,
        get_remote_address(request),
        body.model,
        user.id,
        connectors=body.connectors,
        uploads=body.uploads,
        drive_files=body.drive_files,
    )
    svc.submit(job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/models")
def list_models(request: Request):
    svc = service(request)
    return [
        {"id": m.id, "label": m.label, "provider": m.provider, "default": m.id == svc.default_model} for m in svc.models
    ]


@app.get("/research")
def list_research(request: Request, user: CurrentUser, limit: int = 20):
    return service(request).list_jobs(min(limit, 100), user_id=user.id, include_unowned=user.local)


@app.get("/research/{job_id}")
def get_research(request: Request, job_id: str, user: CurrentUser):
    return _job_or_404(service(request), job_id, user)


@app.get("/research/{job_id}/events")
def watch_research(request: Request, job_id: str, user: CurrentUser):
    """Server-sent events while a job runs: `update` (something changed; fetch the job again),
    `draft` (the next piece of the report as it is written), `reset` (a new draft starts) and
    `done` (the job stopped or is waiting for you). The browser reconnects by itself."""
    svc = service(request)
    _job_or_404(svc, job_id, user)
    if svc.live.full(job_id):
        raise HTTPException(429, "this job is already open in too many windows")

    async def events():
        queue = svc.live.watch(job_id)  # before the first status check, so no change is missed
        try:
            check, ends = True, time.monotonic() + EVENTS_MAX_S
            while time.monotonic() < ends:
                if check and (await run_in_threadpool(svc.get_job_row, job_id)).status not in ACTIVE:
                    yield "event: done\ndata: null\n\n"
                    return
                try:
                    kind, data = await asyncio.wait_for(queue.get(), 15)
                except TimeoutError:
                    check = True
                    yield ": still here\n\n"  # keeps proxies from closing a quiet connection
                    continue
                check = kind == "update"
                yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
        finally:
            svc.live.unwatch(job_id, queue)

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


@app.post("/research/{job_id}/approve", status_code=202)
@limiter.limit("20/minute")
def approve_research(request: Request, job_id: str, body: ApprovalRequest, user: CurrentUser):
    svc = service(request)
    _job_or_404(svc, job_id, user)
    try:
        svc.approve(job_id, body.approved, body.plan, report=body.report)
    except InvalidJobState as e:
        raise HTTPException(409, str(e)) from e
    return {"job_id": job_id, "status": "running" if body.approved else "rejecting"}


@app.post("/research/{job_id}/resume", status_code=202)
@limiter.limit("10/minute")
def resume_research(request: Request, job_id: str, user: CurrentUser):
    svc = service(request)
    _job_or_404(svc, job_id, user)
    _check_spend(svc, user)
    try:
        svc.resume(job_id)
    except InvalidJobState as e:
        raise HTTPException(409, str(e)) from e
    return {"job_id": job_id, "status": "running"}


@app.post("/research/{job_id}/followup", status_code=202)
@limiter.limit(settings.rate_limit)
def ask_followup(request: Request, job_id: str, body: FollowUpRequest, user: CurrentUser):
    svc = service(request)
    _job_or_404(svc, job_id, user)
    _check_spend(svc, user)
    try:
        svc.ask(job_id, body.question)
    except InvalidJobState as e:
        raise HTTPException(409, str(e)) from e
    return {"job_id": job_id, "status": "running"}


@app.get("/research/{job_id}/report")
def get_report(
    request: Request,
    job_id: str,
    user: CurrentUser,
    format: str = "md",
    version: int | None = None,
):
    """`version` picks an earlier report (1 = the original, before any follow-ups)."""
    svc = service(request)
    _job_or_404(svc, job_id, user)
    job = svc.get_job_row(job_id)
    if job.report is None:
        raise HTTPException(409, f"report not ready (status: {job.status})")
    report = job.report if version is None else svc.report_version(job_id, version)
    if report is None:
        raise HTTPException(404, f"no version {version} of this report")
    if format == "json":
        extra = {k: v for k, v in (job.result or {}).items() if k != "versions"}
        return {"job_id": job_id, "question": job.question, "report": report, "evaluation": job.evaluation, **extra}
    return PlainTextResponse(report, media_type="text/markdown; charset=utf-8")


def _examples() -> dict[str, Path]:
    """The checked-in example reports, by slug; the slug must be one of these (no path tricks)."""
    return {p.name.removesuffix(".md"): p for p in sorted(EXAMPLES.glob("*.md"))}


def _example_metrics(path: Path) -> dict:
    metrics = path.with_name(path.name.removesuffix(".md") + ".metrics.json")
    return json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else {}


@app.get("/examples")
def list_examples():
    out = []
    for slug, path in _examples().items():
        m = _example_metrics(path)
        out.append({"slug": slug, "question": m.get("question") or slug, "evaluation": m.get("evaluation")})
    return out


@app.get("/examples/{slug}")
def get_example(slug: str):
    path = _examples().get(slug)
    if path is None:
        raise HTTPException(404, "no such example")
    m = _example_metrics(path)
    return {
        "slug": slug,
        "question": m.get("question") or slug,
        "model": m.get("model"),
        "cost_usd": m.get("cost_usd"),
        "evaluation": m.get("evaluation"),
        "report": path.read_text(encoding="utf-8"),
    }


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/", include_in_schema=False)
def index():
    # Revalidate on every load, so a browser never keeps showing the page from before an update.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

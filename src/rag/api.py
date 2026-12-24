"""FastAPI service.

    uvicorn src.rag.api:app            # dev
    docker compose up                  # Postgres + Redis + API

Auth (either):
  * Authorization: Bearer <JWT>   - users; `sub` + `roles` claims (HS256 by default)
  * X-API-Key: <key>              - service accounts; hashed in config/users.json

Endpoints
  POST /v1/query      grounded answer, citations, citation report, usage, latency
  GET  /v1/modes      whether this server can write answers, or only show passages
  GET  /v1/documents  documents visible to the caller
  GET  /v1/pages/{doc_id}/{page}   a page of one of them, as an image
  POST /v1/locate     where quoted sentences stand on their page
  GET  /              the dashboard (web/)
  GET  /admin/stats   p50/p95 latency, refusals, tokens, cost from the audit log (admin)
  GET  /metrics       Prometheus exposition
  GET  /health        liveness (process is up)
  GET  /ready         readiness (config valid, index reachable and non-empty, Redis up)
"""
from __future__ import annotations

import logging
import mimetypes
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from . import __version__, pages
from .access import Principal, TokenError, UserDirectory, can_access, principal_from_jwt
from .cache import AnswerCache, RateLimiter, get_redis
from .config import settings
from .llm import GenerationError, get_generator, model_name, resolve_backend, what_to_do, writer
from .observability import AuditError, summarize
from .pipeline import MODES, RAGPipeline
from .telemetry import HTTP, RATE_LIMITED, REGISTRY, client_request_id_var, request_id_var, setup_logging

log = logging.getLogger("crag.api")
WEB_DIR = Path(__file__).resolve().parents[2] / "web"

_state: dict[str, Any] = {"pipeline": None, "users": None, "limiter": None}


# ---- dependencies --------------------------------------------------------------
def get_pipeline() -> RAGPipeline:
    if _state["pipeline"] is None:
        try:
            _state["pipeline"] = RAGPipeline(cache=AnswerCache())
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=f"Index not built: {e}") from e
    return _state["pipeline"]


def get_users() -> UserDirectory:
    if _state["users"] is None:
        _state["users"] = UserDirectory.load()
    return _state["users"]


def get_limiter() -> RateLimiter:
    if _state["limiter"] is None:
        _state["limiter"] = RateLimiter()
    return _state["limiter"]


_api_key = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer = HTTPBearer(auto_error=False)


def current_principal(
    request: Request,
    key: str | None = Security(_api_key),
    bearer: HTTPAuthorizationCredentials | None = Security(_bearer),
    users: UserDirectory = Depends(get_users),
) -> Principal:
    principal = None
    if bearer is not None:
        try:
            principal = principal_from_jwt(bearer.credentials)
        except TokenError as e:
            raise HTTPException(401, detail=f"Invalid token: {e}", headers={"WWW-Authenticate": "Bearer"}) from e
    elif key:
        principal = users.authenticate(key)
    if principal is None:
        raise HTTPException(401, detail="Missing or invalid credentials", headers={"WWW-Authenticate": "Bearer"})
    request.state.user_id = principal.user_id
    return principal


def _within_limit(principal: Principal, limiter: RateLimiter, bucket: str = "", times: int = 1) -> Principal:
    ok, retry = limiter.hit(principal.user_id + bucket, times)
    if not ok:
        RATE_LIMITED.inc()
        raise HTTPException(429, detail="Rate limit exceeded", headers={"Retry-After": str(retry)})
    return principal


def rate_limited_principal(
    principal: Principal = Depends(current_principal), limiter: RateLimiter = Depends(get_limiter)
) -> Principal:
    return _within_limit(principal, limiter)


def page_reader(
    principal: Principal = Depends(current_principal), limiter: RateLimiter = Depends(get_limiter)
) -> Principal:
    """Pages cost far less than answers, but drawing them isn't free: ten per question allowed,
    counted apart, so turning pages never uses up the questions."""
    return _within_limit(principal, limiter, ":pages", times=10)


def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin role required")
    return principal


# ---- app -------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"), json_logs=os.environ.get("LOG_JSON", "true") == "true")
    problems = settings.validate()
    if problems:
        for p in problems:
            log.error("config: %s", p)
        if settings.is_prod:
            raise RuntimeError("Refusing to start in prod with invalid config: " + "; ".join(problems))
    try:
        t = time.perf_counter()
        get_pipeline().retriever.warm_up()
        if writer():
            get_generator()      # importing the client library takes seconds too; this sends no request
        log.info("models loaded in %.1f s", time.perf_counter() - t)
    except HTTPException as e:
        log.warning("pipeline not ready at startup: %s", e.detail)
    except Exception:  # noqa: BLE001
        log.exception("could not load the models at startup; the first question will try again")
    yield
    if settings.store_backend == "postgres":
        from .db import close_pool

        close_pool()


app = FastAPI(title="Compliance & Regulatory Q&A Assistant", version=__version__, lifespan=lifespan,
              description="Grounded, citation-first RAG with role-based document access, citation "
                          "verification, caching, rate limiting and full request telemetry.")

if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "X-API-Key", "Content-Type"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = uuid.uuid4().hex          # ours, always: it keys the audit log
    client_rid = "".join(ch for ch in request.headers.get("X-Request-ID", "") if ch.isalnum() or ch in "-_")[:64]
    token = request_id_var.set(rid)
    client_token = client_request_id_var.set(client_rid or None)
    t = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        dur = time.perf_counter() - t
        route = getattr(request.scope.get("route"), "path", "unmatched")
        HTTP.labels(request.method, route, str(status)).observe(dur)
        log.info("request", extra={"method": request.method, "path": route, "status": status,
                                   "duration_ms": round(dur * 1000, 1),
                                   "user_id": getattr(request.state, "user_id", None)})
        client_request_id_var.reset(client_token)
        request_id_var.reset(token)


@app.exception_handler(GenerationError)
async def _gen_error(_request: Request, exc: GenerationError):
    """In development the reply says what to do ("no credit left"). In production that is for
    the log: the person asking can't top up the account."""
    log.error("generation failed (%s): %s", exc.reason, exc)
    passing = exc.reason in ("busy", "network", "unavailable")
    return JSONResponse({"detail": what_to_do("unavailable" if settings.is_prod else exc.reason)},
                        status_code=503, headers={"Retry-After": "5"} if passing or settings.is_prod else None)


@app.exception_handler(AuditError)
async def _audit_error(_request: Request, exc: AuditError):
    return JSONResponse({"detail": "The audit log is unavailable, so the answer was not released. Please retry."},
                        status_code=503, headers={"Retry-After": "5"})


@app.exception_handler(Exception)
async def _unhandled(_request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse({"detail": "Internal error", "request_id": request_id_var.get()}, status_code=500)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["What triggers enhanced due diligence?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["answer", "passages"] = Field(
        default="answer", description="passages: only the closest passages, without a language model")


# ---- routes ------------------------------------------------------------------------
# The dashboard loads nothing from other sites and runs no inline script. The browser asks for a
# newer version on every load, so an updated server never meets last week's script.
ASSET_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"}
DASHBOARD_HEADERS = ASSET_HEADERS | {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
                               "img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
                               "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer"}
MIME_TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2"}
for suffix, kind in MIME_TYPES.items():
    mimetypes.add_type(kind, suffix)       # Windows reads these from its registry, where they can be wrong


class Assets(StaticFiles):
    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(ASSET_HEADERS)
        return response


app.mount("/static", Assets(directory=WEB_DIR, check_dir=False), name="static")


@app.get("/", include_in_schema=False)
def dashboard():
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index), headers=DASHBOARD_HEADERS)
    return JSONResponse({"detail": "Dashboard not found.", "docs": "/docs"}, status_code=404)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/ready")
def ready() -> JSONResponse:
    checks: dict[str, Any] = {"config": not settings.validate()}
    try:
        p = get_pipeline()
        idx = p.retriever.index
        checks["index"] = idx.ping() and idx.n_chunks() > 0
        checks["index_matches_config"] = idx.matches_config()
    except Exception:  # noqa: BLE001
        checks["index"] = False
    if settings.redis_url:
        try:
            checks["redis"] = bool(get_redis().ping())
        except Exception:  # noqa: BLE001
            checks["redis"] = False
    try:
        checks["generator"] = f"{resolve_backend()}:{model_name()}" if writer() else "none: passages only"
    except ValueError:
        checks["generator"] = False
    ok = all(v for v in checks.values())
    return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)


@app.post("/v1/query")
def query(req: QueryRequest, principal: Principal = Depends(rate_limited_principal),
          pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    return pipeline.answer(req.question, top_k=req.top_k, principal=principal, mode=req.mode).to_dict()


@app.get("/v1/modes")
def modes(_: Principal = Depends(current_principal)) -> dict:
    """What a question can get here, and for a written answer, who will read the question."""
    name = writer()
    return {"modes": list(MODES) if name else ["passages"], "writer": name,
            "uses_credit": bool(name) and resolve_backend() != "local"}


# Backwards-compatible alias for v0.1/v0.2 clients and the dashboard.
app.add_api_route("/query", query, methods=["POST"], include_in_schema=False)


def visible_documents(principal: Principal, pipeline: RAGPipeline) -> list[dict]:
    from .schemas import Chunk

    def visible(d):
        return can_access(principal, Chunk("", "", d["doc_id"], d["title"], "", 0, tuple(d["allowed_roles"])))
    return [d for d in pipeline.retriever.index.documents() if visible(d)]


@app.get("/v1/documents")
def documents(principal: Principal = Depends(current_principal),
              pipeline: RAGPipeline = Depends(get_pipeline)) -> list[dict]:
    return visible_documents(principal, pipeline)


def readable_pdf(doc_id: str, principal: Principal, pipeline: RAGPipeline) -> Path:
    """The PDF, if the caller may read it. A restricted document looks like one that doesn't
    exist. The path comes from the index's own list, never from the request."""
    known = {d["doc_id"] for d in visible_documents(principal, pipeline)}
    if doc_id not in known:
        raise HTTPException(404, detail="No such document")
    return settings.data_dir / doc_id


@app.get("/v1/pages/{doc_id}/{page}", response_class=Response)
def page_image(doc_id: str, page: int, width: int = Query(1000, ge=120, le=1800), trim: bool = True,
               principal: Principal = Depends(page_reader),
               pipeline: RAGPipeline = Depends(get_pipeline)) -> Response:
    pdf = readable_pdf(doc_id, principal, pipeline)
    try:
        png = pages.render(pdf, page, width, trim)
    except pages.PageUnavailable as e:
        raise HTTPException(404, detail=f"Page not available: {e}") from e
    log.info("page opened", extra={"user_id": principal.user_id, "doc_id": doc_id, "page": page})
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})   # may be restricted


class LocateRequest(BaseModel):
    doc_id: str = Field(..., max_length=300)
    page: int = Field(..., ge=1)
    page_end: int = Field(default=0, ge=0)
    quotes: list[str] = Field(..., min_length=1, max_length=8)


@app.post("/v1/locate")
def locate(req: LocateRequest, principal: Principal = Depends(page_reader),
           pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    pdf = readable_pdf(req.doc_id, principal, pipeline)
    try:
        return pages.locate(pdf, req.page, req.page_end, [q[:2000] for q in req.quotes])
    except pages.PageUnavailable as e:
        raise HTTPException(404, detail=f"Page not available: {e}") from e


@app.get("/admin/stats")
def stats(_admin: Principal = Depends(require_admin), pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    return summarize(pipeline.logger.read())


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    """Prometheus scrape target. Set METRICS_TOKEN to require `Authorization: Bearer <token>`
    (or keep the port private to the scraper's network)."""
    token = os.environ.get("METRICS_TOKEN")
    if token and request.headers.get("Authorization") != f"Bearer {token}":
        raise HTTPException(401, detail="metrics token required")
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

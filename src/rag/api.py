"""FastAPI service exposing the RAG pipeline. Run:

    uvicorn src.rag.api:app --reload

Open http://127.0.0.1:8000/ for the dashboard, or /docs for the API.

Auth: send `X-API-Key`. Keys map to a user + roles in config/users.json (stored
hashed). Roles decide which documents a user can retrieve (config/acl.json).
Demo keys: demo-aml-key, demo-privacy-key, demo-admin-key.

Endpoints
  POST /query    - grounded answer + citations + citation report + usage/latency
  GET  /metrics  - p50/p95 latency per stage, refusal rate, tokens, cost (admin only)
  GET  /health
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from .access import Principal, UserDirectory
from .observability import QueryLogger, summarize
from .pipeline import RAGPipeline

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

_state: dict[str, Any] = {"pipeline": None, "users": None}


def get_pipeline() -> RAGPipeline:
    if _state["pipeline"] is None:
        try:
            _state["pipeline"] = RAGPipeline()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return _state["pipeline"]


def get_users() -> UserDirectory:
    if _state["users"] is None:
        _state["users"] = UserDirectory.load()
    return _state["users"]


_api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def current_principal(
    key: str | None = Security(_api_key), users: UserDirectory = Depends(get_users)
) -> Principal:
    principal = users.authenticate(key)
    if principal is None:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
    return principal


def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin role required")
    return principal


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_pipeline()
    except HTTPException:
        pass  # index not built yet; surfaced per request as 503
    yield


app = FastAPI(
    title="Compliance & Regulatory Q&A Assistant",
    version="0.2.0",
    description="Grounded, citation-first RAG over a compliance corpus with role-based "
    "document access, citation verification, and per-request latency/cost logging.",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          examples=["What triggers enhanced due diligence?"])
    top_k: int | None = Field(default=None, ge=1, le=20)


@app.get("/", include_in_schema=False)
def dashboard():
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"detail": "Dashboard not found.", "docs": "/docs"}, status_code=404)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query")
def query(
    req: QueryRequest,
    principal: Principal = Depends(current_principal),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict:
    ans = pipeline.answer(req.question, top_k=req.top_k, principal=principal)
    return ans.to_dict()


@app.get("/metrics")
def metrics(
    _admin: Principal = Depends(require_admin),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict:
    logger: QueryLogger = pipeline.logger
    return summarize(logger.read())

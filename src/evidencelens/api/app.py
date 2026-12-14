"""FastAPI application: JSON API and the trace-inspector UI.

The app is dependency-injected so tests (and future deployments) can supply
their own embedder, reranker and LLM without touching global state.
"""

from __future__ import annotations

import secrets
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from evidencelens import __version__
from evidencelens.answer import AnswerService
from evidencelens.api.schemas import (
    AskRequest,
    AskResponse,
    ConversationResponse,
    DocumentDetail,
    DocumentSummary,
    EvidenceModel,
    HealthResponse,
    SearchHitModel,
    SearchRequest,
    SectionSummary,
    TraceSummaryModel,
)
from evidencelens.config import Settings, load_settings
from evidencelens.errors import EvidenceLensError
from evidencelens.generate.llm import LLM, OpenAICompatibleLLM
from evidencelens.index import FastEmbedEmbedder, search_dense, search_lexical
from evidencelens.index.embedding import Embedder
from evidencelens.reason import ConversationStore, HeuristicPlanner, LLMPlanner
from evidencelens.retrieve import CrossEncoderReranker, HybridRetriever
from evidencelens.retrieve.rerank import Reranker
from evidencelens.store.collections import lookup_collection_id
from evidencelens.store.database import Database
from evidencelens.tracing import find_trace_ids, list_traces, load_trace
from evidencelens.verify import VerificationMode

_STATIC_DIR = Path(__file__).parent / "static"


def _default_llm(settings: Settings) -> LLM | None:
    if settings.llm_api_key is None and settings.llm_base_url is None:
        return None
    return OpenAICompatibleLLM(
        model=settings.llm_model,
        base_url=settings.llm_base_url or "https://api.openai.com/v1",
        api_key=settings.llm_api_key,
    )


def _resolve_collection(database: Database, name: str | None) -> str | None:
    if name is None:
        return None
    with database.session() as conn:
        resolved = lookup_collection_id(conn, name)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"collection not found: {name}")
    return resolved


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: LLM | None = None,
    api_token: str | None = None,
) -> FastAPI:
    """Build the EvidenceLens HTTP application.

    ``api_token`` protects ``/api`` routes with a bearer token; the static UI
    remains servable so it can ask for the token.
    """
    resolved = settings if settings is not None else load_settings()
    database = Database(resolved.database_path)

    app = FastAPI(title="EvidenceLens", version=__version__)
    app.state.settings = resolved
    app.state.database = database
    app.state.embedder = (
        embedder if embedder is not None else FastEmbedEmbedder(resolved.embedding_model)
    )
    app.state.reranker = (
        reranker if reranker is not None else CrossEncoderReranker(resolved.reranker_model)
    )
    app.state.llm = llm if llm is not None else _default_llm(resolved)

    @app.middleware("http")
    async def require_token(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if (
            api_token is not None
            and request.url.path.startswith("/api")
            and request.url.path != "/api/health"
        ):
            header = request.headers.get("authorization", "")
            if not secrets.compare_digest(header, f"Bearer {api_token}"):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    def require_database(request: Request) -> Database:
        db: Database = request.app.state.database
        if not db.exists():
            raise HTTPException(
                status_code=503,
                detail="database not initialised; run 'evidencelens db init'",
            )
        return db

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        anchor = database.path.parent
        while not anchor.exists() and anchor != anchor.parent:
            anchor = anchor.parent
        free_mb = shutil.disk_usage(anchor).free // (1024 * 1024) if anchor.exists() else None
        return HealthResponse(
            status="ok",
            version=__version__,
            database=database.exists(),
            disk_free_mb=free_mb,
        )

    @app.get("/api/documents", response_model=list[DocumentSummary])
    def documents(request: Request) -> list[DocumentSummary]:
        db = require_database(request)
        with db.session() as conn:
            rows = conn.execute(
                "SELECT d.id, d.title, d.format, d.source_uri, d.ingested_at,"
                " (SELECT COUNT(*) FROM sections s WHERE s.document_id = d.id) AS sections"
                " FROM documents d ORDER BY d.ingested_at"
            ).fetchall()
        return [
            DocumentSummary(
                id=str(row["id"]),
                title=row["title"],
                format=str(row["format"]),
                source_uri=str(row["source_uri"]),
                section_count=int(row["sections"]),
                ingested_at=str(row["ingested_at"]),
            )
            for row in rows
        ]

    @app.get("/api/documents/{document_id}", response_model=DocumentDetail)
    def document(document_id: str, request: Request) -> DocumentDetail:
        db = require_database(request)
        with db.session() as conn:
            row = conn.execute(
                "SELECT id, title, format, source_uri, ingested_at,"
                " length(content) AS content_length FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"document not found: {document_id}")
            sections = conn.execute(
                "SELECT id, parent_id, level, title, path, char_start, char_end,"
                " page_start, page_end FROM sections WHERE document_id = ?"
                " ORDER BY char_start",
                (document_id,),
            ).fetchall()
        return DocumentDetail(
            id=str(row["id"]),
            title=row["title"],
            format=str(row["format"]),
            source_uri=str(row["source_uri"]),
            ingested_at=str(row["ingested_at"]),
            content_length=int(row["content_length"] or 0),
            sections=[
                SectionSummary(
                    id=str(section["id"]),
                    parent_id=section["parent_id"],
                    level=int(section["level"]),
                    title=section["title"],
                    path=str(section["path"]),
                    char_start=int(section["char_start"]),
                    char_end=int(section["char_end"]),
                    page_start=section["page_start"],
                    page_end=section["page_end"],
                )
                for section in sections
            ],
        )

    @app.post("/api/search", response_model=list[SearchHitModel])
    def search_units(request: Request, payload: SearchRequest) -> list[SearchHitModel]:
        db = require_database(request)
        collection_id = _resolve_collection(db, payload.collection)
        if payload.mode == "dense":
            hits = search_dense(
                db,
                request.app.state.embedder,
                payload.query,
                payload.limit,
                collection_id=collection_id,
            )
        else:
            hits = search_lexical(db, payload.query, payload.limit, collection_id=collection_id)
        return [
            SearchHitModel(
                unit_id=hit.unit_id,
                document_id=hit.document_id,
                text=hit.text,
                breadcrumb=hit.breadcrumb,
                score=hit.score,
                char_start=hit.char_start,
                char_end=hit.char_end,
                page_start=hit.page_start,
                page_end=hit.page_end,
            )
            for hit in hits
        ]

    @app.post("/api/ask", response_model=AskResponse)
    def ask(request: Request, payload: AskRequest) -> AskResponse:
        db = require_database(request)
        llm: LLM | None = request.app.state.llm
        if llm is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "no LLM configured; set EVIDENCELENS_LLM_API_KEY or EVIDENCELENS_LLM_BASE_URL"
                ),
            )
        planner = HeuristicPlanner() if payload.planner == "heuristic" else LLMPlanner(llm)
        retriever = HybridRetriever(db, request.app.state.embedder, request.app.state.reranker)
        service = AnswerService(
            db,
            retriever,
            llm,
            planner=planner,
            verification=VerificationMode(payload.verification),
        )
        try:
            result = service.answer(
                payload.question,
                top_k=payload.top_k,
                collection_id=_resolve_collection(db, payload.collection),
                conversation_id=payload.conversation_id,
            )
        except EvidenceLensError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        verification = result.verification
        return AskResponse(
            answer=result.answer,
            trace_id=result.trace_id,
            status=result.status.value,
            citations=list(result.citations),
            evidence=[
                EvidenceModel(
                    id=item.id,
                    unit_id=item.unit_id,
                    text=item.text,
                    breadcrumb=item.breadcrumb,
                    page_start=item.page_start,
                    page_end=item.page_end,
                    score=item.score,
                )
                for item in result.evidence
            ],
            support_ratio=verification.support_ratio if verification else None,
            support_tier=verification.support_tier.value if verification else None,
            conversation_id=payload.conversation_id,
        )

    @app.post("/api/conversations", response_model=ConversationResponse)
    def create_conversation(request: Request) -> ConversationResponse:
        db = require_database(request)
        return ConversationResponse(id=ConversationStore(db).create())

    @app.get("/api/traces", response_model=list[TraceSummaryModel])
    def traces(request: Request, limit: int = 20) -> list[TraceSummaryModel]:
        db = require_database(request)
        return [
            TraceSummaryModel(
                id=summary.id,
                question=summary.question,
                status=summary.status,
                created_at=summary.created_at,
                duration_ms=summary.duration_ms,
            )
            for summary in list_traces(db, limit=limit)
        ]

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str, request: Request) -> Any:
        db = require_database(request)
        matches = find_trace_ids(db, trace_id)
        if not matches:
            raise HTTPException(status_code=404, detail=f"trace not found: {trace_id}")
        if len(matches) > 1:
            raise HTTPException(status_code=409, detail=f"ambiguous trace id prefix: {trace_id}")
        loaded = load_trace(db, matches[0])
        if loaded is None:
            raise HTTPException(status_code=404, detail=f"trace not found: {trace_id}")
        return loaded.model_dump(mode="json")

    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
    return app

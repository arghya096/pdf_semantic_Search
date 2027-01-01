"""FastAPI app: upload PDFs, (re)index them, run semantic search, and answer questions (RAG)."""

import json
import logging
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import DocumentAgent
from .config import get_settings
from .rag import RagService
from .service import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
kb: KnowledgeBase | None = None
rag: RagService | None = None
agent: DocumentAgent | None = None


def _startup_ingest():
    try:
        kb.ingest()
    except Exception:
        log.exception("Startup ingest failed")


@asynccontextmanager
async def lifespan(_app):
    global kb, rag, agent
    kb = KnowledgeBase()
    rag = RagService(kb)
    agent = DocumentAgent(kb.settings)
    if kb.settings.ingest_on_startup:
        threading.Thread(target=_startup_ingest, name="startup-ingest", daemon=True).start()
    yield
    kb.close()


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


VersionScope = Literal["latest", "all"] | int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "semantic"] = "hybrid"
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    version: VersionScope = "latest"
    source: str | None = Field(default=None, max_length=500)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=30)
    mode: Literal["hybrid", "semantic"] = "hybrid"
    version: VersionScope = "latest"
    source: str | None = Field(default=None, max_length=500)


class CompareRequest(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    from_version: int | None = Field(default=None, ge=1)
    to_version: int | None = Field(default=None, ge=1)
    other_source: str | None = Field(default=None, max_length=500)
    question: str | None = Field(default=None, max_length=2000)
    summarize: bool = True


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


app = FastAPI(title="PDF Semantic Search", version="1.2.0", lifespan=lifespan)
api = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    kb.store.ping()
    return {
        "status": "ok",
        "embedding_model": kb.embedder.model_id,
        "llm_model": rag.model_id,
        "ingest_running": kb.ingest_running,
    }


@api.get("/documents")
def list_documents():
    return {
        "documents": kb.list_documents(),
        "ingest_running": kb.ingest_running,
        "last_ingest": kb.last_ingest,
    }


@api.post("/documents")
def upload_documents(
    files: list[UploadFile] = File(...),
    version_of: str | None = Query(default=None, description="store the upload as a new version of this document"),
):
    if version_of and len(files) != 1:
        raise HTTPException(status_code=400, detail="Upload exactly one file when using version_of")
    saved, rejected = [], []
    for upload in files:
        try:
            saved.append(kb.save_upload(upload.filename, upload.file, as_version_of=version_of))
        except ValueError as exc:
            rejected.append({"file": upload.filename, "error": str(exc)})
        finally:
            upload.file.close()
    summary = kb.ingest(only=set(saved), prune=False) if saved else None
    return {"saved": saved, "rejected": rejected, "ingest": summary}


@api.delete("/documents/{source:path}")
def delete_document(source: str, version: int | None = Query(default=None, ge=1)):
    """Delete the whole document, or only an older version with ?version=N."""
    try:
        deleted = kb.delete_document(source, version)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Document or version not found")
    return {"deleted": source, "version": version}


@api.post("/ingest")
def ingest(reset: bool = False):
    return kb.ingest(reset=reset)


@api.post("/search")
def search(request: SearchRequest):
    try:
        results = kb.search(
            request.query, request.top_k, request.mode, request.min_similarity, request.version, request.source
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"query": request.query, "mode": request.mode, "results": results}


@api.post("/ask")
def ask(request: AskRequest):
    try:
        return {
            "question": request.question,
            **rag.ask(request.question, request.top_k, request.mode, request.version, request.source),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.post("/compare")
def compare(request: CompareRequest):
    """Diff two versions of a document (default: previous vs latest) and explain the changes."""
    try:
        return rag.compare(
            request.source,
            request.from_version,
            request.to_version,
            request.other_source,
            request.question,
            request.summarize,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.post("/agent")
async def run_agent(request: AgentRequest):
    """Research agent: plans its own tool calls against the MCP server and answers with citations."""
    try:
        return await agent.run(request.question)
    except Exception as exc:
        log.exception("Agent run failed")
        raise HTTPException(
            status_code=502,
            detail=f"Agent failed ({type(exc).__name__}); is the MCP server reachable at {kb.settings.mcp_server_url}?",
        ) from exc


@api.post("/agent/stream")
async def run_agent_stream(request: AgentRequest):
    """Server-Sent Events for each agent step: start, tools, llm, tool_call, tool_result, answer, done/error."""

    async def events():
        try:
            async for event in agent.run_stream(request.question):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception:
            log.exception("Streaming agent run failed")

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@api.post("/ask/stream")
def ask_stream(request: AskRequest):
    """Server-Sent Events: a `sources` event, then `token` events, then `done` (or `error`)."""

    def events():
        try:
            for event in rag.ask_stream(
                request.question, request.top_k, request.mode, request.version, request.source
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            log.exception("Streaming answer failed")
            message = str(exc) if isinstance(exc, ValueError) else "Answer generation failed; see server logs"
            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


app.include_router(api)

"""FastAPI app: upload PDFs, (re)index them, and run semantic search."""

import logging
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .service import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
kb: KnowledgeBase | None = None


def _startup_ingest():
    try:
        kb.ingest()
    except Exception:
        log.exception("Startup ingest failed")


@asynccontextmanager
async def lifespan(_app):
    global kb
    kb = KnowledgeBase()
    if kb.settings.ingest_on_startup:
        threading.Thread(target=_startup_ingest, name="startup-ingest", daemon=True).start()
    yield
    kb.close()


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "semantic"] = "hybrid"
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)


app = FastAPI(title="PDF Semantic Search", version="1.0.0", lifespan=lifespan)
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
def upload_documents(files: list[UploadFile] = File(...)):
    saved, rejected = [], []
    for upload in files:
        try:
            saved.append(kb.save_upload(upload.filename, upload.file))
        except ValueError as exc:
            rejected.append({"file": upload.filename, "error": str(exc)})
        finally:
            upload.file.close()
    summary = kb.ingest(only=set(saved), prune=False) if saved else None
    return {"saved": saved, "rejected": rejected, "ingest": summary}


@api.delete("/documents/{source:path}")
def delete_document(source: str):
    try:
        deleted = kb.delete_document(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": source}


@api.post("/ingest")
def ingest(reset: bool = False):
    return kb.ingest(reset=reset)


@api.post("/search")
def search(request: SearchRequest):
    try:
        results = kb.search(request.query, request.top_k, request.mode, request.min_similarity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"query": request.query, "mode": request.mode, "results": results}


app.include_router(api)

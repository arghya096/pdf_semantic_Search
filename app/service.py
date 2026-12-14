"""Knowledge base service used by both the API and the CLI."""

import logging
import os
import tempfile
import threading
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import Embedder
from .pdf_loader import (
    chunk_pages,
    document_title,
    file_sha256,
    find_pdfs,
    read_pages,
    safe_pdf_name,
)
from .store import Store

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000


class KnowledgeBase:
    def __init__(self, settings: Settings | None = None, reset: bool = False):
        self.settings = settings or get_settings()
        self.settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = Embedder(self.settings)
        self.store = Store(self.settings, self.embedder.dim, reset=reset)
        self._lock = threading.Lock()
        self.last_ingest = None

    def close(self):
        self.store.close()

    @property
    def ingest_running(self):
        return self._lock.locked()

    def _source(self, path: Path):
        return path.relative_to(self.settings.pdf_dir).as_posix()

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest(self, reset=False, only=None, prune=True):
        """Index new/changed PDFs. `only` limits work to those sources; prune drops deleted PDFs."""
        with self._lock, self.store.ingest_lock():
            if reset:
                self.store.ensure_schema(reset=True)

            all_paths = find_pdfs(self.settings.pdf_dir)
            paths = [p for p in all_paths if only is None or self._source(p) in only]
            summary = {k: [] for k in ("added", "updated", "unchanged", "skipped", "failed", "removed")}
            log.info("Ingesting %d PDF(s) from %s with %s", len(paths), self.settings.pdf_dir, self.embedder.model_id)

            for path in paths:
                source = self._source(path)
                try:
                    status = self._ingest_file(path, source)
                    summary[status].append(source)
                except Exception as exc:
                    log.exception("Failed to ingest %s", source)
                    summary["failed"].append({"source": source, "error": str(exc)})

            if prune and only is None:
                summary["removed"] = self.store.delete_documents_not_in(
                    [self._source(p) for p in all_paths]
                )

            summary["total_chunks"] = self.store.count_chunks(self.embedder.model_id)
            self.last_ingest = summary
            log.info("Ingest finished: %s", {k: v if isinstance(v, int) else len(v) for k, v in summary.items()})
            return summary

    def _ingest_file(self, path: Path, source: str):
        sha = file_sha256(path)
        existing = self.store.get_document(source)
        if existing and tuple(existing) == (sha, self.embedder.model_id):
            log.info("  = %s unchanged", source)
            return "unchanged"

        pages = read_pages(path)
        if not pages:
            self.store.delete_document(source)
            log.warning("  ! %s has no extractable text (scanned PDF?), skipped", source)
            return "skipped"

        chunks = chunk_pages(pages, self.settings.chunk_chars, self.settings.chunk_overlap_chars)
        title = document_title(path)
        # The title gives each chunk document-level context it lacks on its own.
        vectors = self.embedder.embed_documents([f"{title}\n{c['content']}" for c in chunks])
        self.store.replace_document(
            source, sha, title, len(pages), self.embedder.model_id, chunks, vectors
        )
        log.info("  + %s: %d pages -> %d chunks", source, len(pages), len(chunks))
        return "updated" if existing else "added"

    # ── Documents ─────────────────────────────────────────────────────────────

    def save_upload(self, filename, fileobj):
        """Validate and atomically save an uploaded PDF into the PDF folder; returns its source name."""
        name = safe_pdf_name(filename)
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        fd, tmp_path = tempfile.mkstemp(dir=self.settings.pdf_dir, suffix=".part")
        try:
            size, header = 0, b""
            with os.fdopen(fd, "wb") as out:
                while block := fileobj.read(1 << 20):
                    if len(header) < 5:
                        header += block[: 5 - len(header)]
                    size += len(block)
                    if size > max_bytes:
                        raise ValueError(f"{name} exceeds {self.settings.max_upload_mb} MB")
                    out.write(block)
            if header != b"%PDF-":
                raise ValueError(f"{name} is not a PDF file")
            os.replace(tmp_path, self.settings.pdf_dir / name)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise
        return name

    def delete_document(self, source):
        root = self.settings.pdf_dir.resolve()
        path = (root / source).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".pdf":
            raise ValueError("Invalid document name")
        with self._lock:
            file_deleted = path.is_file()
            path.unlink(missing_ok=True)
            row_deleted = self.store.delete_document(source)
        return file_deleted or row_deleted

    def list_documents(self):
        return self.store.list_documents()

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query, top_k=5, mode="hybrid", min_similarity=0.0):
        query = (query or "").strip()
        if not query or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"Query must be 1-{MAX_QUERY_CHARS} characters")
        vector = self.embedder.embed_query(query)
        results = self.store.search(vector, query, self.embedder.model_id, top_k=top_k, mode=mode)
        return [r for r in results if r["similarity"] >= min_similarity]

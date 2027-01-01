"""Knowledge base service used by both the API and the CLI."""

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import Embedder
from .pdf_loader import (
    chunk_pages,
    diff_pages,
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

    def _resolve_source(self, source):
        root = self.settings.pdf_dir.resolve()
        path = (root / source).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".pdf":
            raise ValueError("Invalid document name")
        return path

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest(self, reset=False, only=None, prune=True):
        """Index new/changed PDFs. A changed PDF becomes a new version; prune drops deleted PDFs."""
        with self._lock, self.store.ingest_lock():
            if reset:
                self.store.ensure_schema(reset=True)

            all_paths = find_pdfs(self.settings.pdf_dir)
            paths = [p for p in all_paths if only is None or self._source(p) in only]
            summary = {k: [] for k in ("added", "updated", "reembedded", "unchanged", "skipped", "failed", "removed")}
            summary["details"] = {}
            log.info("Ingesting %d PDF(s) from %s with %s", len(paths), self.settings.pdf_dir, self.embedder.model_id)

            for path in paths:
                source = self._source(path)
                try:
                    status, detail = self._ingest_file(path, source)
                    summary[status].append(source)
                    if detail:
                        summary["details"][source] = detail
                except Exception as exc:
                    log.exception("Failed to ingest %s", source)
                    summary["failed"].append({"source": source, "error": str(exc)})

            if prune and only is None:
                summary["removed"] = self.store.delete_documents_not_in([self._source(p) for p in all_paths])
                if summary["removed"]:
                    self.store.delete_orphan_chunks()

            summary["total_chunks"] = self.store.count_chunks(self.embedder.model_id)
            self.last_ingest = summary
            log.info("Ingest finished: %s", {k: len(v) for k, v in summary.items() if isinstance(v, list)})
            return summary

    def _embed_new_chunks(self, source, title, chunks):
        """Embed only chunks whose exact text has no stored vector yet for this document and model."""
        known = self.store.existing_chunk_hashes(source, {c["content_hash"] for c in chunks}, self.embedder.model_id)
        pending = {}
        for c in chunks:
            if c["content_hash"] not in known and c["content_hash"] not in pending:
                pending[c["content_hash"]] = c["content"]
        # The title gives each chunk document-level context it lacks on its own.
        vectors = self.embedder.embed_documents([f"{title}\n{content}" for content in pending.values()])
        return {h: (content, v) for (h, content), v in zip(pending.items(), vectors)}

    def _ingest_file(self, path: Path, source: str):
        sha = file_sha256(path)
        latest = self.store.get_version(source)
        if latest and latest["sha256"] == sha:
            if latest["embedding_model"] == self.embedder.model_id:
                log.info("  = %s unchanged (v%d)", source, latest["version"])
                return "unchanged", None
            return "reembedded", self._reembed(source, latest["title"])

        pages = read_pages(path)
        if not pages:
            log.warning("  ! %s has no extractable text (scanned PDF?), skipped", source)
            return "skipped", None

        title = document_title(path)
        chunks = chunk_pages(pages, self.settings.chunk_chars, self.settings.chunk_overlap_chars)
        new_chunks = self._embed_new_chunks(source, title, chunks)
        version = self.store.add_version(
            source, title, sha, path.name, pages, self.embedder.model_id, chunks, new_chunks
        )
        unique = len({c["content_hash"] for c in chunks})
        detail = {"version": version, "chunks": len(chunks), "embedded": len(new_chunks), "reused": unique - len(new_chunks)}
        log.info("  + %s v%d: %d pages -> %d chunks (%d embedded, %d reused)",
                 source, version, len(pages), len(chunks), detail["embedded"], detail["reused"])
        return ("updated" if latest else "added"), detail

    def _reembed(self, source, title):
        """Re-embed every version of a document with the current model, from stored page texts."""
        embedded = 0
        for v in self.store.versions_needing_model(source, self.embedder.model_id):
            pages = [(n, t) for n, t in v["page_texts"]]
            chunks = chunk_pages(pages, self.settings.chunk_chars, self.settings.chunk_overlap_chars)
            new_chunks = self._embed_new_chunks(source, title, chunks)
            self.store.remap_version(v["id"], v["document_id"], self.embedder.model_id, chunks, new_chunks)
            embedded += len(new_chunks)
        log.info("  ~ %s re-embedded with %s (%d chunks)", source, self.embedder.model_id, embedded)
        return {"embedded": embedded}

    # ── Documents ─────────────────────────────────────────────────────────────

    def save_upload(self, filename, fileobj, as_version_of=None):
        """Validate and atomically save an uploaded PDF; returns its source name.

        With as_version_of, the upload replaces that document's file, so the next ingest stores it
        as a new version of that document regardless of the uploaded file name.
        """
        name = safe_pdf_name(filename)
        if as_version_of:
            if not self.store.get_version(as_version_of):
                raise ValueError(f"Unknown document: {as_version_of}")
            target = self._resolve_source(as_version_of)
        else:
            target = self.settings.pdf_dir / name
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".part")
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
            os.replace(tmp_path, target)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise
        return self._source(target)

    def delete_document(self, source, version=None):
        """Delete a whole document (file + all versions) or one older version."""
        path = self._resolve_source(source)
        with self._lock:
            if version is not None:
                return self.store.delete_version(source, int(version))
            file_deleted = path.is_file()
            path.unlink(missing_ok=True)
            row_deleted = self.store.delete_document(source)
            self.store.delete_orphan_chunks()
        return file_deleted or row_deleted

    def list_documents(self):
        return self.store.list_documents()

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query, top_k=5, mode="hybrid", min_similarity=0.0, version="latest", source=None):
        query = (query or "").strip()
        if not query or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"Query must be 1-{MAX_QUERY_CHARS} characters")
        start = time.perf_counter()
        vector = self.embedder.embed_query(query)
        embedded = time.perf_counter()
        results = self.store.search(
            vector, query, self.embedder.model_id, top_k=top_k, mode=mode, version=version, source=source
        )
        log.info("search %r: embed %.0f ms, db %.0f ms, %d results",
                 query[:80], (embedded - start) * 1000, (time.perf_counter() - embedded) * 1000, len(results))
        return [r for r in results if r["similarity"] >= min_similarity]

    # ── Versions ──────────────────────────────────────────────────────────────

    def compare_versions(self, source, from_version=None, to_version=None, other_source=None):
        """Diff two versions (default: previous vs latest), or the latest of two documents."""
        target_source = other_source or source
        if from_version is None and to_version is None and not other_source:
            numbers = self.store.version_numbers(source)
            if len(numbers) < 2:
                raise ValueError(f"{source} has only one version; upload a new version to compare")
            from_version, to_version = numbers[-2], numbers[-1]

        old = self.store.get_version(source, from_version)
        new = self.store.get_version(target_source, to_version)
        if not old or not new:
            raise ValueError("Version not found")
        if old["id"] == new["id"]:
            raise ValueError("Choose two different versions")

        old_pages = [(n, t) for n, t in old["page_texts"]]
        new_pages = [(n, t) for n, t in new["page_texts"]]
        changes, stats = diff_pages(old_pages, new_pages)

        old_chunks = self.store.version_chunks(old["id"])
        new_chunks = self.store.version_chunks(new["id"])
        stats.update(
            {
                "chunks_old": len(old_chunks),
                "chunks_new": len(new_chunks),
                "chunks_unchanged": len(old_chunks.keys() & new_chunks.keys()),
                "chunks_added": len(new_chunks.keys() - old_chunks.keys()),
                "chunks_removed": len(old_chunks.keys() - new_chunks.keys()),
            }
        )

        def describe(v):
            return {"source": v["source"], "version": v["version"], "label": v["label"],
                    "pages": v["pages"], "ingested_at": v["ingested_at"].isoformat()}

        return {
            "from": describe(old),
            "to": describe(new),
            "stats": stats,
            "changes": changes,
            "added_chunk_ids": [new_chunks[h]["id"] for h in new_chunks.keys() - old_chunks.keys()],
            "removed_chunk_ids": [old_chunks[h]["id"] for h in old_chunks.keys() - new_chunks.keys()],
        }

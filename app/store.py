"""PostgreSQL + pgvector storage for versioned documents.

Tables (prefix = KB_TABLE_PREFIX):
  <p>_documents        one row per logical document (source path)
  <p>_versions         one row per ingested version: hash, page texts (for diffs), latest flag
  <p>_chunks           unique chunk texts + embeddings per document and model, shared by versions
  <p>_version_chunks   which chunks make up each version, in order, with page ranges
"""

import logging
import re
import time
import zlib
from contextlib import contextmanager

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .config import Settings

log = logging.getLogger(__name__)

RRF_K = 60
# Over-fetch, because HNSW candidates from non-matching versions are filtered out afterwards.
SEARCH_CANDIDATES = 100
CONNECT_TIMEOUT_S = 60


def _keyword_query(text):
    # OR the terms so long natural-language questions still match partially.
    terms = sorted(set(re.findall(r"[a-z0-9]{3,}", text.lower())))
    return " | ".join(terms)


def _wait_for_database(conninfo):
    deadline = time.monotonic() + CONNECT_TIMEOUT_S
    while True:
        try:
            with psycopg.connect(conninfo, autocommit=True) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                return
        except psycopg.OperationalError as exc:
            if time.monotonic() > deadline:
                raise
            log.info("Waiting for database: %s", exc)
            time.sleep(2)


def _scope(version="latest", source=None):
    """SQL condition (on aliases v, d) and params selecting which versions are searchable."""
    parts, params = [], {}
    if version in (None, "latest"):
        parts.append("v.is_latest")
    elif version != "all":
        parts.append("v.version = %(scope_version)s")
        params["scope_version"] = int(version)
    if source:
        parts.append("d.source = %(scope_source)s")
        params["scope_source"] = source
    return sql.SQL(" AND ".join(parts) or "TRUE"), params


class Store:
    def __init__(self, settings: Settings, dim: int, reset: bool = False):
        self.dim = dim
        prefix = settings.table_prefix
        self.names = {
            "docs": f"{prefix}_documents",
            "versions": f"{prefix}_versions",
            "chunks": f"{prefix}_chunks",
            "vchunks": f"{prefix}_version_chunks",
        }
        self.ids = {k: sql.Identifier(v) for k, v in self.names.items()}
        # One lock per table set, so instances with different KB_TABLE_PREFIX ingest in parallel.
        self.ingest_lock_id = zlib.crc32(prefix.encode())

        _wait_for_database(settings.database_url)
        self.pool = ConnectionPool(
            settings.database_url,
            min_size=1,
            max_size=settings.db_pool_size,
            kwargs={"autocommit": True},
            configure=register_vector,
            open=True,
        )
        self.pool.wait(timeout=CONNECT_TIMEOUT_S)
        self.ensure_schema(reset=reset)

    def close(self):
        self.pool.close()

    def ping(self):
        with self.pool.connection() as conn:
            conn.execute("SELECT 1")

    def _q(self, text):
        return sql.SQL(text).format(**self.ids)

    # ── Schema ────────────────────────────────────────────────────────────────

    def ensure_schema(self, reset=False):
        with self.pool.connection() as conn, conn.transaction():
            if reset:
                conn.execute(self._q("DROP TABLE IF EXISTS {vchunks}, {versions}, {chunks}, {docs} CASCADE"))

            legacy = conn.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_name = %s AND column_name = 'sha256'",
                (self.names["docs"],),
            ).fetchone()
            if legacy:
                raise RuntimeError(
                    "The database uses the pre-versioning schema. Rebuild it with: "
                    "python -m app.cli ingest --reset"
                )

            conn.execute(self._q(
                """
                CREATE TABLE IF NOT EXISTS {docs} (
                    id         BIGSERIAL PRIMARY KEY,
                    source     TEXT        NOT NULL UNIQUE,
                    title      TEXT        NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            ))
            conn.execute(self._q(
                """
                CREATE TABLE IF NOT EXISTS {versions} (
                    id              BIGSERIAL PRIMARY KEY,
                    document_id     BIGINT      NOT NULL REFERENCES {docs}(id) ON DELETE CASCADE,
                    version         INT         NOT NULL,
                    sha256          TEXT        NOT NULL,
                    label           TEXT,
                    pages           INT         NOT NULL,
                    page_texts      JSONB       NOT NULL,
                    embedding_model TEXT        NOT NULL,
                    is_latest       BOOLEAN     NOT NULL DEFAULT false,
                    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (document_id, version)
                )
                """
            ))
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {chunks} (
                        id              BIGSERIAL PRIMARY KEY,
                        document_id     BIGINT NOT NULL REFERENCES {docs}(id) ON DELETE CASCADE,
                        content_hash    TEXT   NOT NULL,
                        embedding_model TEXT   NOT NULL,
                        content         TEXT   NOT NULL,
                        embedding       vector({dim}) NOT NULL,
                        content_tsv     tsvector GENERATED ALWAYS AS
                                        (to_tsvector('english', content)) STORED,
                        UNIQUE (document_id, content_hash, embedding_model)
                    )
                    """
                ).format(dim=sql.Literal(self.dim), **self.ids)
            )
            conn.execute(self._q(
                """
                CREATE TABLE IF NOT EXISTS {vchunks} (
                    version_id  BIGINT NOT NULL REFERENCES {versions}(id) ON DELETE CASCADE,
                    chunk_id    BIGINT NOT NULL REFERENCES {chunks}(id) ON DELETE CASCADE,
                    chunk_index INT    NOT NULL,
                    page_start  INT    NOT NULL,
                    page_end    INT    NOT NULL,
                    PRIMARY KEY (version_id, chunk_index)
                )
                """
            ))

            stored_dim = conn.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (self.names["chunks"],),
            ).fetchone()[0]
            if stored_dim != self.dim:
                raise RuntimeError(
                    f"Table {self.names['chunks']} stores {stored_dim}-dimension vectors but the "
                    f"embedding model produces {self.dim}. Rebuild with: python -m app.cli ingest --reset"
                )

            for table, name, using in (
                ("chunks", "embedding_hnsw", "hnsw (embedding vector_cosine_ops)"),
                ("chunks", "content_tsv_gin", "gin (content_tsv)"),
                ("vchunks", "chunk_id_idx", "btree (chunk_id)"),
                ("versions", "document_idx", "btree (document_id)"),
            ):
                conn.execute(
                    sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {table} USING " + using).format(
                        idx=sql.Identifier(f"{self.names[table]}_{name}"), table=self.ids[table]
                    )
                )
            conn.execute(
                sql.SQL("CREATE UNIQUE INDEX IF NOT EXISTS {idx} ON {versions} (document_id) WHERE is_latest").format(
                    idx=sql.Identifier(f"{self.names['versions']}_one_latest"), **self.ids
                )
            )

    @contextmanager
    def ingest_lock(self):
        """Serialize ingestion across processes (API workers and CLI)."""
        with self.pool.connection() as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", (self.ingest_lock_id,))
            try:
                yield
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", (self.ingest_lock_id,))

    # ── Versions ──────────────────────────────────────────────────────────────

    def get_version(self, source, version=None):
        """A version of a document (latest when version is None), or None."""
        condition = "v.is_latest" if version is None else "v.version = %(version)s"
        with self.pool.connection() as conn:
            row = conn.execute(
                self._q(
                    "SELECT v.id, v.document_id, d.source, d.title, v.version, v.sha256, v.label, v.pages, "
                    "v.page_texts, v.embedding_model, v.ingested_at, v.is_latest "
                    "FROM {versions} v JOIN {docs} d ON d.id = v.document_id "
                    "WHERE d.source = %(source)s AND " + condition
                ),
                {"source": source, "version": version},
            ).fetchone()
        if not row:
            return None
        keys = ("id", "document_id", "source", "title", "version", "sha256", "label", "pages",
                "page_texts", "embedding_model", "ingested_at", "is_latest")
        return dict(zip(keys, row))

    def version_numbers(self, source):
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT v.version FROM {versions} v JOIN {docs} d ON d.id = v.document_id "
                    "WHERE d.source = %s ORDER BY v.version"
                ),
                (source,),
            ).fetchall()
        return [r[0] for r in rows]

    def existing_chunk_hashes(self, source, hashes, model_id):
        """Hashes that already have an embedding for this document and model."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT c.content_hash FROM {chunks} c JOIN {docs} d ON d.id = c.document_id "
                    "WHERE d.source = %s AND c.embedding_model = %s AND c.content_hash = ANY(%s)"
                ),
                (source, model_id, list(hashes)),
            ).fetchall()
        return {r[0] for r in rows}

    def _insert_chunks_and_mapping(self, conn, doc_id, version_id, model_id, chunks, new_chunks):
        with conn.cursor() as cur:
            cur.executemany(
                self._q(
                    "INSERT INTO {chunks} (document_id, content_hash, embedding_model, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"
                ),
                [
                    (doc_id, h, model_id, content, np.asarray(vector, dtype=np.float32))
                    for h, (content, vector) in new_chunks.items()
                ],
            )
        ids = dict(
            conn.execute(
                self._q(
                    "SELECT content_hash, id FROM {chunks} "
                    "WHERE document_id = %s AND embedding_model = %s AND content_hash = ANY(%s)"
                ),
                (doc_id, model_id, list({c["content_hash"] for c in chunks})),
            ).fetchall()
        )
        with conn.cursor() as cur:
            cur.executemany(
                self._q(
                    "INSERT INTO {vchunks} (version_id, chunk_id, chunk_index, page_start, page_end) "
                    "VALUES (%s, %s, %s, %s, %s)"
                ),
                [(version_id, ids[c["content_hash"]], c["chunk_index"], c["page_start"], c["page_end"]) for c in chunks],
            )

    def add_version(self, source, title, sha256, label, pages, model_id, chunks, new_chunks):
        """Store a new latest version. new_chunks: {content_hash: (content, vector)} not yet embedded."""
        with self.pool.connection() as conn, conn.transaction():
            doc_id = conn.execute(
                self._q(
                    "INSERT INTO {docs} (source, title) VALUES (%s, %s) "
                    "ON CONFLICT (source) DO UPDATE SET title = EXCLUDED.title RETURNING id"
                ),
                (source, title),
            ).fetchone()[0]
            version = conn.execute(
                self._q("SELECT COALESCE(max(version), 0) + 1 FROM {versions} WHERE document_id = %s"),
                (doc_id,),
            ).fetchone()[0]
            conn.execute(
                self._q("UPDATE {versions} SET is_latest = false WHERE document_id = %s AND is_latest"),
                (doc_id,),
            )
            version_id = conn.execute(
                self._q(
                    "INSERT INTO {versions} (document_id, version, sha256, label, pages, page_texts, "
                    "embedding_model, is_latest) VALUES (%s, %s, %s, %s, %s, %s, %s, true) RETURNING id"
                ),
                (doc_id, version, sha256, label, len(pages), Jsonb([[n, t] for n, t in pages]), model_id),
            ).fetchone()[0]
            self._insert_chunks_and_mapping(conn, doc_id, version_id, model_id, chunks, new_chunks)
        return version

    def remap_version(self, version_id, document_id, model_id, chunks, new_chunks):
        """Point an existing version at chunks embedded with a different model."""
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(self._q("DELETE FROM {vchunks} WHERE version_id = %s"), (version_id,))
            self._insert_chunks_and_mapping(conn, document_id, version_id, model_id, chunks, new_chunks)
            conn.execute(
                self._q("UPDATE {versions} SET embedding_model = %s WHERE id = %s"), (model_id, version_id)
            )
        self.delete_orphan_chunks()

    def versions_needing_model(self, source, model_id):
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT v.id, v.document_id, v.version, v.page_texts FROM {versions} v "
                    "JOIN {docs} d ON d.id = v.document_id "
                    "WHERE d.source = %s AND v.embedding_model <> %s ORDER BY v.version"
                ),
                (source, model_id),
            ).fetchall()
        return [{"id": r[0], "document_id": r[1], "version": r[2], "page_texts": r[3]} for r in rows]

    def version_chunks(self, version_id):
        """{content_hash: {"id", "page_start", "page_end"}} for a version (first occurrence)."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT c.content_hash, c.id, vc.page_start, vc.page_end FROM {vchunks} vc "
                    "JOIN {chunks} c ON c.id = vc.chunk_id WHERE vc.version_id = %s ORDER BY vc.chunk_index"
                ),
                (version_id,),
            ).fetchall()
        result = {}
        for h, chunk_id, page_start, page_end in rows:
            result.setdefault(h, {"id": chunk_id, "page_start": page_start, "page_end": page_end})
        return result

    def rank_chunks(self, query_vector, chunk_ids, model_id, top_k):
        """Most similar chunks among the given ids (used to focus a version diff on a question)."""
        if not chunk_ids:
            return []
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT id, content, 1 - (embedding <=> %s) FROM {chunks} "
                    "WHERE id = ANY(%s) AND embedding_model = %s ORDER BY embedding <=> %s LIMIT %s"
                ),
                (np.asarray(query_vector, dtype=np.float32), list(chunk_ids), model_id,
                 np.asarray(query_vector, dtype=np.float32), top_k),
            ).fetchall()
        return [{"id": r[0], "content": r[1], "similarity": round(float(r[2]), 4)} for r in rows]

    # ── Deletion ──────────────────────────────────────────────────────────────

    def delete_orphan_chunks(self):
        with self.pool.connection() as conn:
            return conn.execute(
                self._q(
                    "DELETE FROM {chunks} c WHERE NOT EXISTS "
                    "(SELECT 1 FROM {vchunks} vc WHERE vc.chunk_id = c.id)"
                )
            ).rowcount

    def delete_document(self, source):
        with self.pool.connection() as conn:
            deleted = conn.execute(self._q("DELETE FROM {docs} WHERE source = %s"), (source,)).rowcount > 0
        return deleted

    def delete_version(self, source, version):
        """Delete one non-latest version; returns False if it does not exist."""
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                self._q(
                    "SELECT v.id, v.is_latest FROM {versions} v JOIN {docs} d ON d.id = v.document_id "
                    "WHERE d.source = %s AND v.version = %s"
                ),
                (source, version),
            ).fetchone()
            if not row:
                return False
            if row[1]:
                raise ValueError(
                    "The latest version matches the PDF on disk; delete the whole document, "
                    "or upload a newer version first"
                )
            conn.execute(self._q("DELETE FROM {versions} WHERE id = %s"), (row[0],))
        self.delete_orphan_chunks()
        return True

    def delete_documents_not_in(self, sources):
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q("DELETE FROM {docs} WHERE NOT (source = ANY(%s)) RETURNING source"),
                (list(sources),),
            ).fetchall()
        return sorted(r[0] for r in rows)

    # ── Listing ───────────────────────────────────────────────────────────────

    def list_documents(self):
        with self.pool.connection() as conn:
            rows = conn.execute(
                self._q(
                    """
                    SELECT d.source, d.title, v.version, v.label, v.pages, v.embedding_model,
                           v.ingested_at, v.is_latest,
                           (SELECT count(*) FROM {vchunks} vc WHERE vc.version_id = v.id) AS chunks
                    FROM {docs} d JOIN {versions} v ON v.document_id = d.id
                    ORDER BY d.source, v.version
                    """
                )
            ).fetchall()
        documents = {}
        for source, title, version, label, pages, model, ingested_at, is_latest, chunks in rows:
            doc = documents.setdefault(source, {"source": source, "title": title, "versions": []})
            entry = {
                "version": version,
                "label": label,
                "pages": pages,
                "chunks": chunks,
                "embedding_model": model,
                "ingested_at": ingested_at.isoformat(),
                "is_latest": is_latest,
            }
            doc["versions"].append(entry)
            if is_latest:
                doc.update({k: entry[k] for k in ("pages", "chunks", "embedding_model", "ingested_at")})
                doc["latest_version"] = version
        return list(documents.values())

    def count_chunks(self, model_id):
        with self.pool.connection() as conn:
            return conn.execute(
                self._q("SELECT count(*) FROM {chunks} WHERE embedding_model = %s"), (model_id,)
            ).fetchone()[0]

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query_vector, query_text, model_id, top_k=5, mode="hybrid", version="latest", source=None):
        """Semantic (cosine) or hybrid (cosine + full-text, fused with RRF) search over chosen versions."""
        condition, scope_params = _scope(version, source)
        visible = sql.SQL(
            "EXISTS (SELECT 1 FROM {vchunks} vc JOIN {versions} v ON v.id = vc.version_id "
            "JOIN {docs} d ON d.id = v.document_id WHERE vc.chunk_id = c.id AND {cond})"
        ).format(cond=condition, **self.ids)
        keywords = _keyword_query(query_text)
        hybrid = mode == "hybrid" and bool(keywords)

        semantic = sql.SQL(
            """
            semantic AS (
                SELECT c.id, 1 - (c.embedding <=> %(qvec)s) AS similarity,
                       row_number() OVER (ORDER BY c.embedding <=> %(qvec)s) AS rank
                FROM {chunks} c
                WHERE c.embedding_model = %(model)s AND {visible}
                ORDER BY c.embedding <=> %(qvec)s
                LIMIT %(candidates)s
            )
            """
        ).format(visible=visible, **self.ids)

        if hybrid:
            ranking = sql.SQL(
                """
                , keyword AS (
                    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.content_tsv, q) DESC) AS rank
                    FROM {chunks} c CROSS JOIN to_tsquery('english', %(qtext)s) q
                    WHERE c.embedding_model = %(model)s AND c.content_tsv @@ q AND {visible}
                    ORDER BY ts_rank_cd(c.content_tsv, q) DESC
                    LIMIT %(candidates)s
                ),
                fused AS (
                    SELECT COALESCE(s.id, k.id) AS id,
                           COALESCE(1.0 / (%(rrf_k)s + s.rank), 0)
                         + COALESCE(1.0 / (%(rrf_k)s + k.rank), 0) AS score
                    FROM semantic s FULL OUTER JOIN keyword k ON k.id = s.id
                )
                """
            ).format(visible=visible, **self.ids)
        else:
            ranking = sql.SQL(", fused AS (SELECT id, similarity AS score FROM semantic)")

        query = sql.SQL(
            """
            WITH {semantic} {ranking}
            SELECT b.source, b.title, b.version, b.page_start, b.page_end, c.content,
                   1 - (c.embedding <=> %(qvec)s) AS similarity, f.score
            FROM fused f
            JOIN {chunks} c ON c.id = f.id
            CROSS JOIN LATERAL (
                SELECT d.source, d.title, v.version, vc.page_start, vc.page_end
                FROM {vchunks} vc
                JOIN {versions} v ON v.id = vc.version_id
                JOIN {docs} d ON d.id = v.document_id
                WHERE vc.chunk_id = c.id AND {cond}
                ORDER BY v.version DESC, vc.chunk_index
                LIMIT 1
            ) b
            ORDER BY f.score DESC
            LIMIT %(top_k)s
            """
        ).format(semantic=semantic, ranking=ranking, cond=condition, **self.ids)

        params = {
            "qvec": np.asarray(query_vector, dtype=np.float32),
            "qtext": keywords,
            "model": model_id,
            "candidates": max(SEARCH_CANDIDATES, top_k),
            "rrf_k": RRF_K,
            "top_k": top_k,
            **scope_params,
        }
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(params["candidates"])))
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "source": r[0],
                "title": r[1],
                "version": r[2],
                "page_start": r[3],
                "page_end": r[4],
                "content": r[5],
                "similarity": round(float(r[6]), 4),
                "score": round(float(r[7]), 6),
            }
            for r in rows
        ]

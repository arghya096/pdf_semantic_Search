"""PostgreSQL + pgvector storage: schema, writes, and hybrid/semantic search."""

import logging
import re
import time
import zlib
from contextlib import contextmanager

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg_pool import ConnectionPool

from .config import Settings

log = logging.getLogger(__name__)

RRF_K = 60
SEARCH_CANDIDATES = 40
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


class Store:
    def __init__(self, settings: Settings, dim: int, reset: bool = False):
        self.dim = dim
        self.docs_name = f"{settings.table_prefix}_documents"
        self.chunks_name = f"{settings.table_prefix}_chunks"
        self.docs = sql.Identifier(self.docs_name)
        self.chunks = sql.Identifier(self.chunks_name)
        # One lock per table set, so instances with different KB_TABLE_PREFIX ingest in parallel.
        self.ingest_lock_id = zlib.crc32(settings.table_prefix.encode())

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

    # ── Schema ────────────────────────────────────────────────────────────────

    def ensure_schema(self, reset=False):
        ids = {"docs": self.docs, "chunks": self.chunks}
        with self.pool.connection() as conn, conn.transaction():
            if reset:
                conn.execute(sql.SQL("DROP TABLE IF EXISTS {chunks}, {docs}").format(**ids))
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {docs} (
                        id              BIGSERIAL PRIMARY KEY,
                        source          TEXT        NOT NULL UNIQUE,
                        sha256          TEXT        NOT NULL,
                        title           TEXT        NOT NULL,
                        pages           INT         NOT NULL,
                        embedding_model TEXT        NOT NULL,
                        ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                ).format(**ids)
            )
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {chunks} (
                        id          BIGSERIAL PRIMARY KEY,
                        document_id BIGINT NOT NULL REFERENCES {docs}(id) ON DELETE CASCADE,
                        chunk_index INT    NOT NULL,
                        page_start  INT    NOT NULL,
                        page_end    INT    NOT NULL,
                        content     TEXT   NOT NULL,
                        embedding   vector({dim}) NOT NULL,
                        content_tsv tsvector GENERATED ALWAYS AS
                                    (to_tsvector('english', content)) STORED,
                        UNIQUE (document_id, chunk_index)
                    )
                    """
                ).format(dim=sql.Literal(self.dim), **ids)
            )

            stored_dim = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (self.chunks_name,),
            ).fetchone()[0]
            if stored_dim != self.dim:
                raise RuntimeError(
                    f"Table {self.chunks_name} stores {stored_dim}-dimension vectors but the "
                    f"embedding model produces {self.dim}. Rebuild with: python -m app.cli ingest --reset"
                )

            for name, using in (
                ("embedding_hnsw", "hnsw (embedding vector_cosine_ops)"),
                ("content_tsv_gin", "gin (content_tsv)"),
                ("document_id_idx", "btree (document_id)"),
            ):
                conn.execute(
                    sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {chunks} USING " + using).format(
                        idx=sql.Identifier(f"{self.chunks_name}_{name}"), **ids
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

    # ── Documents ─────────────────────────────────────────────────────────────

    def get_document(self, source):
        with self.pool.connection() as conn:
            return conn.execute(
                sql.SQL("SELECT sha256, embedding_model FROM {docs} WHERE source = %s").format(
                    docs=self.docs
                ),
                (source,),
            ).fetchone()

    def replace_document(self, source, sha256, title, pages, model_id, chunks, vectors):
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(sql.SQL("DELETE FROM {docs} WHERE source = %s").format(docs=self.docs), (source,))
            doc_id = conn.execute(
                sql.SQL(
                    "INSERT INTO {docs} (source, sha256, title, pages, embedding_model) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING id"
                ).format(docs=self.docs),
                (source, sha256, title, pages, model_id),
            ).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany(
                    sql.SQL(
                        "INSERT INTO {chunks} (document_id, chunk_index, page_start, page_end, "
                        "content, embedding) VALUES (%s, %s, %s, %s, %s, %s)"
                    ).format(chunks=self.chunks),
                    [
                        (
                            doc_id,
                            c["chunk_index"],
                            c["page_start"],
                            c["page_end"],
                            c["content"],
                            np.asarray(v, dtype=np.float32),
                        )
                        for c, v in zip(chunks, vectors)
                    ],
                )

    def delete_document(self, source):
        with self.pool.connection() as conn:
            return (
                conn.execute(
                    sql.SQL("DELETE FROM {docs} WHERE source = %s").format(docs=self.docs), (source,)
                ).rowcount
                > 0
            )

    def delete_documents_not_in(self, sources):
        with self.pool.connection() as conn:
            rows = conn.execute(
                sql.SQL("DELETE FROM {docs} WHERE NOT (source = ANY(%s)) RETURNING source").format(
                    docs=self.docs
                ),
                (list(sources),),
            ).fetchall()
        return sorted(r[0] for r in rows)

    def list_documents(self):
        with self.pool.connection() as conn:
            rows = conn.execute(
                sql.SQL(
                    """
                    SELECT d.source, d.title, d.pages, d.embedding_model, d.ingested_at,
                           count(c.id) AS chunks
                    FROM {docs} d LEFT JOIN {chunks} c ON c.document_id = d.id
                    GROUP BY d.id ORDER BY d.source
                    """
                ).format(docs=self.docs, chunks=self.chunks)
            ).fetchall()
        return [
            {
                "source": r[0],
                "title": r[1],
                "pages": r[2],
                "embedding_model": r[3],
                "ingested_at": r[4].isoformat(),
                "chunks": r[5],
            }
            for r in rows
        ]

    def count_chunks(self, model_id):
        with self.pool.connection() as conn:
            return conn.execute(
                sql.SQL(
                    "SELECT count(*) FROM {chunks} c JOIN {docs} d ON d.id = c.document_id "
                    "WHERE d.embedding_model = %s"
                ).format(docs=self.docs, chunks=self.chunks),
                (model_id,),
            ).fetchone()[0]

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query_vector, query_text, model_id, top_k=5, mode="hybrid"):
        """Semantic (cosine) search, or hybrid: cosine + full-text fused with Reciprocal Rank Fusion."""
        ids = {"docs": self.docs, "chunks": self.chunks}
        keywords = _keyword_query(query_text)
        params = {
            "qvec": np.asarray(query_vector, dtype=np.float32),
            "qtext": keywords,
            "model": model_id,
            "candidates": max(SEARCH_CANDIDATES, top_k),
            "rrf_k": RRF_K,
            "top_k": top_k,
        }

        if mode == "semantic" or not keywords:
            query = sql.SQL(
                """
                SELECT d.source, d.title, c.chunk_index, c.page_start, c.page_end, c.content,
                       1 - (c.embedding <=> %(qvec)s) AS similarity,
                       1 - (c.embedding <=> %(qvec)s) AS score
                FROM {chunks} c JOIN {docs} d ON d.id = c.document_id
                WHERE d.embedding_model = %(model)s
                ORDER BY c.embedding <=> %(qvec)s
                LIMIT %(top_k)s
                """
            ).format(**ids)
        else:
            query = sql.SQL(
                """
                WITH semantic AS (
                    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> %(qvec)s) AS rank
                    FROM {chunks} c JOIN {docs} d ON d.id = c.document_id
                    WHERE d.embedding_model = %(model)s
                    ORDER BY c.embedding <=> %(qvec)s
                    LIMIT %(candidates)s
                ),
                keyword AS (
                    SELECT c.id,
                           row_number() OVER (ORDER BY ts_rank_cd(c.content_tsv, q) DESC) AS rank
                    FROM {chunks} c
                    JOIN {docs} d ON d.id = c.document_id
                    CROSS JOIN to_tsquery('english', %(qtext)s) q
                    WHERE d.embedding_model = %(model)s AND c.content_tsv @@ q
                    ORDER BY ts_rank_cd(c.content_tsv, q) DESC
                    LIMIT %(candidates)s
                ),
                fused AS (
                    SELECT COALESCE(s.id, k.id) AS id,
                           COALESCE(1.0 / (%(rrf_k)s + s.rank), 0)
                         + COALESCE(1.0 / (%(rrf_k)s + k.rank), 0) AS score
                    FROM semantic s FULL OUTER JOIN keyword k ON k.id = s.id
                )
                SELECT d.source, d.title, c.chunk_index, c.page_start, c.page_end, c.content,
                       1 - (c.embedding <=> %(qvec)s) AS similarity, f.score
                FROM fused f
                JOIN {chunks} c ON c.id = f.id
                JOIN {docs} d ON d.id = c.document_id
                ORDER BY f.score DESC
                LIMIT %(top_k)s
                """
            ).format(**ids)

        with self.pool.connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "source": r[0],
                "title": r[1],
                "chunk_index": r[2],
                "page_start": r[3],
                "page_end": r[4],
                "content": r[5],
                "similarity": round(float(r[6]), 4),
                "score": round(float(r[7]), 6),
            }
            for r in rows
        ]

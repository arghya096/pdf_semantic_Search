"""Compare exact search, HNSW and IVFFlat in pgvector: recall, latency, build time and memory.

Runs on a separate benchmark table, so the app's tables and indexes are not touched.
No embedding API calls are made.

  python -m app.benchmark --source synthetic --rows 100000     # clustered random vectors
  python -m app.benchmark --source chunks                      # vectors already ingested from PDFs
  python -m app.benchmark --ef-search 10,40,100 --probes 1,10,30 --out results.json
"""

import argparse
import json
import math
import statistics
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from .config import get_settings

BLOCK_BYTES = 8192
SETTINGS_TO_REPORT = (
    "shared_buffers",
    "effective_cache_size",
    "work_mem",
    "maintenance_work_mem",
    "max_parallel_maintenance_workers",
)


def _int_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def _mb(num_bytes):
    return num_bytes / (1024 * 1024)


# ── Data ──────────────────────────────────────────────────────────────────────

class SyntheticData:
    """Gaussian clusters on the unit sphere, closer to real embeddings than uniform noise."""

    def __init__(self, dim, clusters, seed):
        self.rng = np.random.default_rng(seed)
        self.centers = self.rng.standard_normal((clusters, dim)).astype(np.float32)
        self.dim = dim

    def sample(self, count):
        labels = self.rng.integers(0, len(self.centers), count)
        noise = self.rng.standard_normal((count, self.dim)).astype(np.float32)
        data = self.centers[labels] + 0.6 * noise
        return data / np.linalg.norm(data, axis=1, keepdims=True)


def create_table(conn, table, dim):
    conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
    conn.execute(
        sql.SQL("CREATE TABLE {} (id BIGINT PRIMARY KEY, embedding vector({}) NOT NULL)").format(
            table, sql.Literal(dim)
        )
    )


def load_synthetic(conn, table, rows, data: SyntheticData, batch=10_000):
    copy_sql = sql.SQL("COPY {} (id, embedding) FROM STDIN WITH (FORMAT BINARY)").format(table)
    with conn.cursor() as cur, cur.copy(copy_sql) as copy:
        copy.set_types(["int8", "vector"])
        for start in range(0, rows, batch):
            for offset, vector in enumerate(data.sample(min(batch, rows - start))):
                copy.write_row((start + offset, vector))


def load_chunks(conn, table, chunks_table):
    conn.execute(
        sql.SQL("INSERT INTO {} (id, embedding) SELECT id, embedding FROM {}").format(
            table, chunks_table
        )
    )


# ── Measurement ───────────────────────────────────────────────────────────────

def _plan_nodes(plan):
    yield plan["Node Type"]
    for child in plan.get("Plans", []):
        yield from _plan_nodes(child)


def run_queries(conn, table, queries, k, session_settings, explain_count):
    """Return latencies (ms), result ids, buffers touched per query and plan node types."""
    query = sql.SQL("SELECT id FROM {} ORDER BY embedding <=> %s LIMIT %s").format(table)
    explain = sql.SQL("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ") + query
    latencies, results, buffers, nodes = [], [], [], set()

    with conn.transaction():
        for name, value in session_settings.items():
            conn.execute(sql.SQL("SET LOCAL {} = {}").format(sql.Identifier(*name.split(".")), sql.Literal(str(value))))

        for vector in queries[: min(10, len(queries))]:  # warm the cache
            conn.execute(query, (vector, k)).fetchall()

        for vector in queries:
            start = time.perf_counter()
            rows = conn.execute(query, (vector, k)).fetchall()
            latencies.append((time.perf_counter() - start) * 1000)
            results.append([r[0] for r in rows])

        for vector in queries[:explain_count]:
            plan = conn.execute(explain, (vector, k)).fetchone()[0]
            plan = json.loads(plan) if isinstance(plan, str) else plan
            top = plan[0]["Plan"]
            buffers.append(top.get("Shared Hit Blocks", 0) + top.get("Shared Read Blocks", 0))
            nodes.update(_plan_nodes(top))

    return latencies, results, buffers, nodes


def recall_at_k(approx, exact, k):
    k = max(1, min(k, len(exact[0]) if exact else k))
    return statistics.mean(len(set(a[:k]) & set(e[:k])) / k for a, e in zip(approx, exact))


def summarize(method, params, latencies, results, exact, buffers, nodes, k, build_s=None, index_bytes=None):
    ordered = sorted(latencies)
    return {
        "method": method,
        "params": params,
        "recall": round(recall_at_k(results, exact, k), 4),
        "avg_ms": round(statistics.mean(latencies), 3),
        "p50_ms": round(ordered[len(ordered) // 2], 3),
        "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3),
        "buffers_kb_per_query": round(statistics.mean(buffers) * BLOCK_BYTES / 1024, 1) if buffers else None,
        "build_s": round(build_s, 2) if build_s is not None else None,
        "index_mb": round(_mb(index_bytes), 2) if index_bytes is not None else None,
        "plan": ", ".join(sorted(nodes)),
    }


def relation_bytes(conn, name):
    return conn.execute("SELECT pg_relation_size(%s::regclass)", (name,)).fetchone()[0]


def build_index(conn, table, index_name, method, with_params, maintenance_work_mem):
    conn.execute(sql.SQL("SET maintenance_work_mem = {}").format(sql.Literal(maintenance_work_mem)))
    options = sql.SQL(", ").join(
        sql.SQL("{} = {}").format(sql.Identifier(k), sql.Literal(v)) for k, v in with_params.items()
    )
    start = time.perf_counter()
    conn.execute(
        sql.SQL("CREATE INDEX {} ON {} USING {} (embedding vector_cosine_ops) WITH ({})").format(
            sql.Identifier(index_name), table, sql.SQL(method), options
        )
    )
    build_s = time.perf_counter() - start
    return build_s, relation_bytes(conn, index_name)


# ── Report ────────────────────────────────────────────────────────────────────

def print_table(rows):
    columns = [
        ("method", "Method"), ("params", "Params"), ("recall", "Recall@k"),
        ("avg_ms", "Avg ms"), ("p50_ms", "P50 ms"), ("p95_ms", "P95 ms"),
        ("buffers_kb_per_query", "KB read/query"), ("build_s", "Build s"),
        ("index_mb", "Index MB"), ("plan", "Plan"),
    ]
    cells = [[("" if r[key] is None else str(r[key])) for key, _ in columns] for r in rows]
    widths = [max(len(title), *(len(c[i]) for c in cells)) for i, (_, title) in enumerate(columns)]
    print("  ".join(title.ljust(w) for (_, title), w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for c in cells:
        print("  ".join(v.ljust(w) for v, w in zip(c, widths)))


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m app.benchmark", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "chunks"], default="synthetic")
    parser.add_argument("--rows", type=int, default=100_000, help="synthetic rows")
    parser.add_argument("--dim", type=int, default=settings.embedding_dim or 768, help="synthetic dimensions")
    parser.add_argument("--clusters", type=int, default=100, help="synthetic clusters")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument("--ef-search", type=_int_list, default=[10, 40, 100, 200])
    parser.add_argument("--ivf-lists", type=int, default=0, help="0 = rows/1000 (sqrt(rows) above 1M)")
    parser.add_argument("--probes", type=_int_list, default=[1, 5, 10, 20])
    parser.add_argument("--maintenance-work-mem", default="512MB")
    parser.add_argument("--explain-queries", type=int, default=20, help="queries measured with EXPLAIN BUFFERS")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep", action="store_true", help="keep the benchmark table afterwards")
    parser.add_argument("--out", help="write results as JSON")
    args = parser.parse_args()

    table_name = f"{settings.table_prefix}_bench"
    table = sql.Identifier(table_name)
    chunks_table = sql.Identifier(f"{settings.table_prefix}_chunks")

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)

        if args.source == "synthetic":
            data = SyntheticData(args.dim, args.clusters, args.seed)
            print(f"Loading {args.rows:,} synthetic {args.dim}-dim vectors ...")
            create_table(conn, table, args.dim)
            load_synthetic(conn, table, args.rows, data)
            queries = list(data.sample(args.queries))
        else:
            dim = conn.execute(
                sql.SQL("SELECT vector_dims(embedding) FROM {} LIMIT 1").format(chunks_table)
            ).fetchone()
            if not dim:
                raise SystemExit("No ingested chunks found; run `python -m app.cli ingest` first.")
            create_table(conn, table, dim[0])
            load_chunks(conn, table, chunks_table)
            stored = [r[0] for r in conn.execute(sql.SQL("SELECT embedding FROM {}").format(table))]
            rng = np.random.default_rng(args.seed)
            queries = [stored[i] for i in rng.integers(0, len(stored), args.queries)]

        conn.execute(sql.SQL("ANALYZE {}").format(table))
        rows = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(table)).fetchone()[0]
        k = min(args.k, rows)
        lists = args.ivf_lists or max(1, rows // 1000 if rows <= 1_000_000 else int(math.sqrt(rows)))

        info = {
            "rows": rows,
            "dim": len(queries[0]),
            "queries": len(queries),
            "k": k,
            "table_mb": round(_mb(relation_bytes(conn, table_name)), 2),
            "pgvector": conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0],
            "settings": {
                name: conn.execute(sql.SQL("SHOW {}").format(sql.Identifier(name))).fetchone()[0]
                for name in SETTINGS_TO_REPORT
            },
        }
        print(json.dumps(info, indent=2))
        results = []

        print("Exact search (sequential scan) ...")
        lat, exact, buf, nodes = run_queries(conn, table, queries, k, {}, args.explain_queries)
        results.append(summarize("exact", "-", lat, exact, exact, buf, nodes, k))

        hnsw_index = f"{table_name}_hnsw"
        print(f"Building HNSW (m={args.hnsw_m}, ef_construction={args.hnsw_ef_construction}) ...")
        build_s, size = build_index(
            conn, table, hnsw_index, "hnsw",
            {"m": args.hnsw_m, "ef_construction": args.hnsw_ef_construction},
            args.maintenance_work_mem,
        )
        for ef in args.ef_search:
            lat, res, buf, nodes = run_queries(
                conn, table, queries, k,
                {"hnsw.ef_search": ef, "enable_seqscan": "off"}, args.explain_queries,
            )
            results.append(summarize("hnsw", f"ef_search={ef}", lat, res, exact, buf, nodes, k, build_s, size))
        conn.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(hnsw_index)))

        ivf_index = f"{table_name}_ivfflat"
        print(f"Building IVFFlat (lists={lists}) ...")
        build_s, size = build_index(conn, table, ivf_index, "ivfflat", {"lists": lists}, args.maintenance_work_mem)
        for probes in args.probes:
            if probes > lists:
                continue
            lat, res, buf, nodes = run_queries(
                conn, table, queries, k,
                {"ivfflat.probes": probes, "enable_seqscan": "off"}, args.explain_queries,
            )
            results.append(
                summarize("ivfflat", f"lists={lists}, probes={probes}", lat, res, exact, buf, nodes, k, build_s, size)
            )
        conn.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(ivf_index)))

        if not args.keep:
            conn.execute(sql.SQL("DROP TABLE {}").format(table))

    print()
    print_table(results)
    print(
        "\nRecall@k is measured against exact search. KB read/query = shared buffers touched (EXPLAIN BUFFERS)."
        "\nIndex MB is the memory the index needs in shared_buffers / OS cache to stay fast."
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"info": info, "results": results}, f, indent=2)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

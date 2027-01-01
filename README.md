# PDF Semantic Search

A self-hosted app that turns a folder of PDFs into a searchable knowledge base.
You add PDFs; it extracts the text, converts it into embeddings with Gemini or OpenAI,
stores them in PostgreSQL + pgvector, and answers natural-language questions by
returning the most relevant passages, with the source file and page numbers.

---

## What it does

1. **Reads PDFs** from `data/pdfs/` (sub-folders included) or from browser uploads.
2. **Extracts text page by page** and splits it into overlapping chunks
   (~1200 characters, 200 overlap) so each passage keeps its surrounding context and page numbers.
3. **Creates embeddings** for every chunk with one of:
   - Google Gemini — `gemini-embedding-001` (default, 768 dimensions)
   - OpenAI — `text-embedding-3-small` (1536 dimensions)
   - Azure OpenAI — your embedding deployment
4. **Stores** chunks and vectors in PostgreSQL with the pgvector extension:
   - HNSW index for fast cosine-similarity search
   - GIN full-text index for keyword search
5. **Searches** in two modes:
   - `semantic` — nearest neighbours by meaning (vector cosine similarity)
   - `hybrid` (default) — vector search + keyword search, merged with Reciprocal Rank Fusion,
     so both paraphrased questions and exact terms (part numbers, codes) are found
6. **Keeps the index in sync** — each PDF's SHA-256 is stored, so only new or changed files are
   processed, and PDFs removed from the folder are removed from the index.
7. **Keeps every version of a document** — a changed PDF (same file name, or uploaded "as new version
   of") becomes v2, v3, … Unchanged passages are shared between versions and embedded only once, and
   `/api/compare` shows and explains what changed between any two versions.

```
            ┌───────────── ingest ─────────────┐
PDFs ──► page text ──► chunks ──► embeddings ──► PostgreSQL + pgvector
                                                    ▲
question ──► query embedding ──► hybrid search ─────┘ ──► top passages (file, pages, score)
```

### Ways to use it
| Interface | How |
|---|---|
| Web UI | http://localhost:8000 — ask (LLM answer), search, upload (also as new version), compare versions, re-scan, delete |
| REST API | `/api/ask`, `/api/ask/stream`, `/api/search`, `/api/compare`, `/api/documents`, `/api/ingest` — Swagger at http://localhost:8000/docs |
| CLI | `python -m app.cli ingest \| search \| ask \| docs \| add-version \| compare` |

### Project layout
```
pdf-semantic-search/
├── app/
│   ├── api.py          FastAPI app (web UI + REST API)
│   ├── cli.py          command line: ingest / search / ask / docs
│   ├── service.py      ingestion, upload handling, search orchestration
│   ├── rag.py          LLM answers over retrieved passages (LangChain)
│   ├── benchmark.py    exact vs HNSW vs IVFFlat comparison
│   ├── compare.py      same questions to two instances (e.g. cloud vs local models)
│   ├── mcp_server.py   MCP server: knowledge base as tools (FastMCP, stdio / streamable HTTP)
│   ├── agent.py        single research agent using the MCP tools (LangGraph ReAct)
│   ├── pdf_loader.py   PDF text extraction and chunking
│   ├── embeddings.py   Gemini / OpenAI / Azure OpenAI embedding clients
│   ├── store.py        PostgreSQL + pgvector schema, writes, hybrid search
│   ├── config.py       settings from environment / .env
│   └── static/index.html
├── data/pdfs/          ← put your PDFs here (5 sample manuals included)
├── tests/
├── docker-compose.yml  PostgreSQL+pgvector and the app
├── Dockerfile
├── requirements.txt
└── .env.example        configuration template
```

---

## Architecture

![Architecture](docs/architecture.png)

Source: [docs/architecture.svg](docs/architecture.svg) (editable; the PNG is a rendered copy).

### Components
```mermaid
flowchart LR
    subgraph Client
        UI[Web UI]
        CLI[CLI]
        EXT[Other services / scripts]
    end

    subgraph Host["Host (e.g. MacBook, Docker Desktop)"]
        subgraph App["app container (FastAPI + uvicorn)"]
            API[api.py<br/>REST + SSE]
            SVC[service.py<br/>ingest / upload / search]
            RAG[rag.py<br/>LangChain prompt + chat model]
            LOAD[pdf_loader.py<br/>pypdf + chunking]
            EMB[embeddings.py]
            STORE[store.py<br/>psycopg pool]
        end
        PDFS[(data/pdfs<br/>bind mount)]
        subgraph DB["db container"]
            PG[(PostgreSQL 16 + pgvector<br/>HNSW + GIN indexes)]
        end
        PGA[pgAdmin<br/>optional]
    end

    subgraph Cloud["External APIs"]
        EAPI[Embedding API<br/>Gemini / OpenAI]
        LAPI[Chat LLM API<br/>Gemini / OpenAI]
    end

    UI & CLI & EXT --> API
    API --> SVC & RAG
    RAG --> SVC
    SVC --> LOAD --> PDFS
    SVC --> EMB --> EAPI
    SVC --> STORE --> PG
    RAG --> LAPI
    PGA --> PG
```

What runs where:
| Work | Runs on | Cost driver |
|---|---|---|
| PDF parsing, chunking | Host CPU (app container) | PDF size; single-threaded per file |
| Embeddings (documents + questions) | Embedding API | Tokens, provider rate limits, network latency |
| Vector + keyword search | Host CPU/RAM (Postgres) | Index size vs. RAM |
| Answer generation | LLM API | Prompt tokens (≈ passages × chunk size) + output tokens |

### Ingestion flow
```mermaid
sequenceDiagram
    participant U as Upload / folder re-scan
    participant S as service.py
    participant P as pdf_loader.py
    participant E as Embedding API
    participant DB as PostgreSQL + pgvector

    U->>S: ingest()
    S->>DB: pg_advisory_lock (one ingest at a time)
    loop each PDF
        S->>DB: latest version sha256 + model?
        alt unchanged
            S-->>S: skip
        else new or changed
            S->>P: read_pages() + chunk_pages() (content-defined cuts, hash per chunk)
            S->>DB: which chunk hashes already have a vector?
            S->>E: embed only the new chunks (rate-limited batches, RETRIEVAL_DOCUMENT)
            E-->>S: vectors (re-normalised)
            S->>DB: one transaction: new version, new chunks, version→chunk links, mark latest
        end
    end
    S->>DB: delete documents whose PDFs were removed
    S->>DB: release lock
```

### Question answering (RAG) flow
```mermaid
sequenceDiagram
    participant C as Client
    participant A as api.py /api/ask(/stream)
    participant R as rag.py
    participant E as Embedding API
    participant DB as PostgreSQL + pgvector
    participant L as LLM API

    C->>A: question
    A->>R: ask_stream(question)
    R->>E: embed question (RETRIEVAL_QUERY)
    R->>DB: hybrid search: HNSW cosine top-40 + full-text top-40, fused with RRF
    DB-->>R: top-k passages (source, pages, similarity)
    R->>R: number passages [1..k], fit ASK_MAX_CONTEXT_CHARS
    R-->>C: SSE "sources"
    R->>L: LangChain: ChatPromptTemplate | chat model | StrOutputParser
    L-->>R: streamed tokens
    R-->>C: SSE "token" ... "done"
```

How RAG is implemented (`app/rag.py`):
1. **Retrieve** — reuses the search pipeline (`KnowledgeBase.search`): the question is embedded with the
   query task type, then hybrid search ranks chunks by Reciprocal Rank Fusion of vector and keyword ranks.
   Passages below `ASK_MIN_SIMILARITY` are dropped.
2. **Assemble context** — passages are numbered `[1]..[k]` with file name and pages and packed until
   `ASK_MAX_CONTEXT_CHARS` is reached.
3. **Prompt** — a system prompt restricts the model to the supplied sources, requires `[n]` citations,
   tells it to say when the answer is not present, and to treat document text as data, not instructions
   (prompt-injection guard). Sources are wrapped in `<sources>` delimiters.
4. **Generate** — a LangChain LCEL chain `prompt | chat_model | StrOutputParser()`; `invoke()` for
   `/api/ask`, `stream()` for `/api/ask/stream` (Server-Sent Events). If retrieval returns nothing,
   the LLM is not called.
5. **Return** — answer text plus the exact passages used, so every citation can be checked.

### Data model
```mermaid
erDiagram
    kb_documents ||--o{ kb_versions : has
    kb_documents ||--o{ kb_chunks : owns
    kb_versions ||--o{ kb_version_chunks : "made of"
    kb_chunks ||--o{ kb_version_chunks : "shared by"
    kb_documents {
        bigint id PK
        text source UK
        text title
    }
    kb_versions {
        bigint id PK
        bigint document_id FK
        int version
        text sha256
        jsonb page_texts "for diffs and re-embedding"
        text embedding_model
        bool is_latest
    }
    kb_chunks {
        bigint id PK
        bigint document_id FK
        text content_hash "unique per document + model"
        text content
        vector embedding "HNSW cosine"
        tsvector content_tsv "GIN"
    }
    kb_version_chunks {
        bigint version_id FK
        bigint chunk_id FK
        int chunk_index
        int page_start
        int page_end
    }
```

### Scaling on one machine (e.g. a MacBook)

Rough sizing for research papers (about 15 pages, ~70 chunks per paper with the default 1200/200 chunking;
~300 tokens per chunk). Measure your own numbers with the queries in [Browsing the database](#browsing-the-database).

| Papers | Chunks | Storage at 768 dims (≈ 9–10 KB/chunk incl. indexes) | Embedding tokens to ingest |
|---|---|---|---|
| 100 | ~7k | ~70 MB | ~2 M |
| 1,000 | ~70k | ~0.7 GB | ~21 M |
| 10,000 | ~700k | ~7 GB | ~210 M |

At 1536 dimensions storage roughly doubles. Check your provider's pricing and rate limits for the token column.

Where the limits are:
- **Ingestion speed is bound by the embedding API**, not the Mac: ~2 batch requests per paper; PDFs are
  processed one at a time. Rate-limit errors (429) are retried with back-off; lower
  `EMBEDDING_BATCH_SIZE` if they persist.
- **Search latency stays in milliseconds** while the HNSW index fits in memory
  (`shared_buffers` + OS cache). Once it doesn't, latency jumps because index pages are read from disk.
- **Answer latency (1–10 s) is dominated by the LLM API**; retrieval is a small fraction.
- **Docker Desktop memory**: containers can only use what Docker Desktop is given
  (Settings → Resources). Raise it before raising Postgres memory.
- **Concurrency**: one uvicorn process, a DB pool of `DB_POOL_SIZE` (5) connections, ingestion
  serialized. Fine for personal use; for many users add uvicorn workers and a job queue for ingestion.

Tuning for a 16 GB Mac (Docker Desktop given ~8 GB), set in `.env`:
```ini
PG_SHARED_BUFFERS=2GB
PG_EFFECTIVE_CACHE_SIZE=5GB
PG_MAINTENANCE_WORK_MEM=2GB
```
Then `docker compose up -d`.

How to see what the Mac can take:
```bash
docker stats                                                   # live CPU / memory per container
docker compose exec db psql -U kb kb -c "SELECT pg_size_pretty(pg_total_relation_size('kb_chunks')) AS chunks, pg_size_pretty(pg_relation_size('kb_chunks_embedding_hnsw')) AS hnsw;"
docker compose exec app python -m app.benchmark --rows 500000 --dim 768   # simulate a larger corpus
```

Next steps when one machine is not enough:
| Stage | Change |
|---|---|
| More data | `halfvec` (half-precision vectors) to halve index memory; larger `shared_buffers` |
| Better answers | Re-ranking step (retrieve 20 → rerank → top 6), section-aware chunking for papers |
| More users | Several uvicorn workers; background ingestion queue (e.g. Celery/RQ) |
| Production | Managed PostgreSQL with pgvector (Cloud SQL / RDS / Azure), app on a container platform |

---

## Setting it up on a system

Pick **Option A (Docker)** unless you cannot run Docker. It works the same on Windows, Linux and macOS.

### Before you start: get an embedding API key
You need a key for one provider:
- **Gemini:** https://aistudio.google.com/apikey
- **OpenAI:** https://platform.openai.com/api-keys
- **Azure OpenAI:** endpoint URL, API key and the name of an embedding deployment
  (e.g. `text-embedding-3-small`)

The machine needs outbound HTTPS access to that provider.

### Option A — Docker (recommended)

**1. Install Docker**
- Windows / macOS: install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it.
- Linux (Ubuntu): `curl -fsSL https://get.docker.com | sh`, then `sudo usermod -aG docker $USER` and log in again.

Check: `docker compose version` prints v2.x.

**2. Copy the project to the machine** and open a terminal in the `pdf-semantic-search` folder.

**3. Create the configuration file**
```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
```
Edit `.env` and set at least:
```ini
POSTGRES_PASSWORD=<a strong password>
DATABASE_URL=postgresql://kb:<same password>@localhost:5432/kb
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=<your key>
```
For OpenAI use `EMBEDDING_PROVIDER=openai` with `OPENAI_API_KEY`; for Azure use
`EMBEDDING_PROVIDER=azure_openai` with `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`
and `EMBEDDING_MODEL=<deployment name>`.

**4. Add your PDFs** to `data/pdfs/` (remove the sample manuals if you don't need them).

**5. Start**
```bash
docker compose up -d --build
docker compose logs -f app      # wait for "Ingest finished", then Ctrl+C
```

**6. Verify**
```bash
curl http://localhost:8000/health
docker compose exec app python -m app.cli docs
docker compose exec app python -m app.cli search "your question here"
```
Open http://localhost:8000 in a browser.

Day-to-day:
| Task | Command |
|---|---|
| Stop | `docker compose down` |
| Start again | `docker compose up -d` |
| Update after code changes | `docker compose up -d --build` |
| Reset everything (deletes the database) | `docker compose down -v` |

### Option B — Without Docker (Python + local PostgreSQL)

**1. Install Python 3.10+**
- Windows: https://www.python.org/downloads/ (tick "Add python.exe to PATH")
- Ubuntu: `sudo apt install python3 python3-venv python3-pip`

**2. Install PostgreSQL 16 with pgvector**
- Ubuntu / Debian:
  ```bash
  sudo apt install -y postgresql-common
  sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh
  sudo apt install -y postgresql-16 postgresql-16-pgvector
  ```
- macOS: `brew install postgresql@16 pgvector`
- Windows: pgvector has to be compiled with Visual Studio; it is much simpler to run just the
  database in Docker: `docker compose up -d db`.

**3. Create the database** (skip if you used `docker compose up -d db`)
```bash
sudo -u postgres psql -c "CREATE USER kb WITH PASSWORD 'change-me';"
sudo -u postgres psql -c "CREATE DATABASE kb OWNER kb;"
sudo -u postgres psql -d kb -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

**4. Install the app**
```bash
cd pdf-semantic-search
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit DATABASE_URL, EMBEDDING_PROVIDER and the API key
```

**5. Build the vector database and start the app**
```bash
python -m app.cli ingest                         # reads data/pdfs, embeds, stores in pgvector
uvicorn app.api:app --host 0.0.0.0 --port 8000   # web UI + API
```

**6. Verify:** open http://localhost:8000, or run `python -m app.cli search "your question"`.

To run it as a Linux service, create `/etc/systemd/system/pdf-search.service`:
```ini
[Unit]
Description=PDF Semantic Search
After=network.target postgresql.service

[Service]
WorkingDirectory=/opt/pdf-semantic-search
ExecStart=/opt/pdf-semantic-search/.venv/bin/uvicorn app.api:app --host 0.0.0.0 --port 8000
Restart=on-failure
User=pdfsearch

[Install]
WantedBy=multi-user.target
```
Then `sudo systemctl enable --now pdf-search`.

---

## Using it

### Adding PDFs
- **Web UI:** choose files → **Upload & index** (indexed immediately).
- **Folder:** copy files into `data/pdfs/`, then click **Re-scan folder**, call
  `POST /api/ingest`, or run `python -m app.cli ingest`.

Only new or modified PDFs are embedded, so re-scanning is cheap.

### CLI
```bash
python -m app.cli ingest                       # index new/changed PDFs
python -m app.cli ingest --reset               # drop tables and re-embed everything
python -m app.cli ingest --pdf-dir /path/pdfs  # index a different folder
python -m app.cli docs                         # list indexed documents
python -m app.cli search "lightning strike procedure" --top-k 5 --mode hybrid
python -m app.cli search "lightning strike procedure" --json
```
With Docker, prefix with `docker compose exec app`.

### REST API
```bash
# Search
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "what to do after a lightning strike", "top_k": 5, "mode": "hybrid", "min_similarity": 0.3}'

# Upload (indexed immediately)
curl -X POST http://localhost:8000/api/documents -F "files=@manual.pdf" -F "files=@guide.pdf"

# List, delete, re-scan
curl http://localhost:8000/api/documents
curl -X DELETE http://localhost:8000/api/documents/manual.pdf
curl -X POST "http://localhost:8000/api/ingest"
```
If `APP_API_KEY` is set, add `-H "X-API-Key: <key>"` (in the web UI, enter it in the API key box).

Example search response:
```json
{
  "query": "what to do after a lightning strike",
  "mode": "hybrid",
  "results": [
    {
      "source": "03_lightning_strike_damage_procedure.pdf",
      "title": "Lightning Strike Damage Procedure",
      "chunk_index": 0,
      "page_start": 1,
      "page_end": 1,
      "content": "...",
      "similarity": 0.81,
      "score": 0.0328
    }
  ]
}
```
- `similarity` — cosine similarity between question and passage (higher is closer).
- `score` — ranking score; in hybrid mode this is the RRF score.

### Ask: LLM answers with citations (RAG)
The question is embedded, the top passages are retrieved with hybrid search, and a chat model
(LangChain: Gemini `gemini-2.5-flash` or OpenAI `gpt-4o-mini` by default) answers **only from those
passages**, citing them as `[1]`, `[2]`. If nothing relevant is found it says so instead of guessing.

```bash
# JSON answer
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" \
  -d '{"question": "How does multi-head attention differ from single-head attention?"}'

# Streaming (Server-Sent Events: sources, then tokens, then done)
curl -N -X POST http://localhost:8000/api/ask/stream -H "Content-Type: application/json" \
  -d '{"question": "What problem does LoRA solve?", "top_k": 8}'

# CLI
python -m app.cli ask "What are the main limitations of retrieval-augmented generation?"
```
Response of `/api/ask`: `{"question", "answer", "sources": [{"n", "source", "page_start", "page_end", "similarity", "content"}], "model"}`.
The web UI has an **Ask** box that streams the answer and lists the cited sources.

Settings: `LLM_PROVIDER` (defaults to `EMBEDDING_PROVIDER`), `LLM_MODEL`, `LLM_TEMPERATURE`,
`ASK_TOP_K` (passages sent, default 6), `ASK_MAX_CONTEXT_CHARS` (default 16000),
`ASK_MIN_SIMILARITY` (drop weak passages before the LLM sees them).

### Local open-source models (Ollama) and side-by-side comparison
Embeddings and the LLM can run on your own machine instead of an API, using
[Ollama](https://ollama.com). On a Mac, run Ollama **natively** (not in Docker): Docker containers on
macOS cannot use the Apple GPU, so a model inside Docker would run on CPU only.

```bash
# 1. Install and start Ollama (macOS: brew install ollama && ollama serve, or the desktop app)
ollama pull nomic-embed-text     # embeddings, 768 dims, ~270 MB
ollama pull llama3.1:8b          # LLM, ~4.7 GB (alternatives: qwen2.5:7b, gemma3:4b, mistral)

# 2. Start a second instance that uses only local models, on port 8001
docker compose --profile local up -d --build app-local
docker compose logs -f app-local   # first run embeds all PDFs locally

# 3. Ask both instances the same questions
python3 -m app.compare "What problem does LoRA solve?"
python3 -m app.compare --questions questions.txt --out comparison.md
```

How it fits together:
- `app` (port 8000) keeps your API models; `app-local` (port 8001) uses `EMBEDDING_PROVIDER=ollama`
  and `LLM_PROVIDER=ollama`. Both read the same `data/pdfs/` and the same Postgres, but store vectors in
  separate tables (`kb_*` and `kb_local_*`), because different embedding models produce incompatible vectors.
- `app.compare` prints, per question, both answers, their top sources, and timings
  (total, retrieval = query embedding + search, generation). It needs only Python, no packages.
- After uploading a PDF to one instance, click **Re-scan folder** on the other to index it there too.
- You can also mix: e.g. local embeddings with a Gemini LLM (`EMBEDDING_PROVIDER=ollama`, `LLM_PROVIDER=gemini`).

Settings for the `ollama` provider:
| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Compose uses `http://host.docker.internal:11434` for `app-local` |
| `EMBEDDING_MODEL` / `LOCAL_EMBEDDING_MODEL` | `nomic-embed-text` | Also `embeddinggemma`, `mxbai-embed-large`, `bge-m3`; dimensions are detected automatically |
| `LLM_MODEL` / `LOCAL_LLM_MODEL` | `llama3.1:8b` | Any chat model pulled in Ollama |
| `OLLAMA_NUM_CTX` | `8192` | Context window; Ollama's small default would silently cut off the retrieved passages |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` | per model | Task prefixes, e.g. `search_query: ` / `search_document: ` for nomic |

Watching the Mac's resources while comparing (Ollama runs outside Docker, so `docker stats` does not show it):
```bash
ollama ps                                  # loaded models, memory, CPU/GPU split
top -o cpu                                 # ollama process CPU
sudo powermetrics --samplers gpu_power -i 1000   # GPU usage and power
docker stats                               # app / db containers
```
Rough expectations on Apple Silicon: an 8B model at 4-bit needs ~5–6 GB of unified memory and generates
roughly 20–40 tokens/s on M-series chips; local embedding of a paper takes a few seconds. Use the
`timings_ms` from `app.compare` for real numbers on your machine.

### About similarity scores
Cosine scores from modern embedding models are compressed into a narrow, high band: with
`gemini-embedding-001`, strongly relevant passages often score ~0.75–0.85 and unrelated ones ~0.55–0.65.
A score of 0.79 is normal; what matters is the **ranking** and the gap between relevant and
irrelevant passages. Judge quality with a small set of questions whose correct passages you know
(recall@k), not with the absolute number, and set `ASK_MIN_SIMILARITY` from those observations.

---

## Document versions and change analysis

### How versions are created
- **Same file, new content:** overwrite `data/pdfs/report.pdf` and re-scan (or upload a file with the
  same name). Its SHA-256 differs, so it is stored as the next version.
- **Different file name:** upload it "as new version of" an existing document (UI drop-down,
  `POST /api/documents?version_of=report.pdf`, or `python -m app.cli add-version report_rev2.pdf --of report.pdf`).
  The file replaces the document's PDF on disk; the old version stays in the database.
- The PDF on disk is always the latest version. Older versions live only in the database
  (their text and chunks), so they can be searched and compared without the old files.

### Storing only what changed
Chunk boundaries are **content-defined**: a chunk ends after a line whose hash marks it as a cut point
(once a minimum size is reached), not at a fixed character position. Inserting or editing text therefore
changes only the chunk containing the edit and the next one (through the overlap); every other chunk of the
new version is byte-identical to the old one. Chunks are stored once per document, keyed by a hash of
their text, and versions point at them through `kb_version_chunks`:

```
v1: [A][B][C][D][E][F]          kb_chunks: A B C D E F  (6 embedded)
v2: [A][B][C'][D'][E][F]        kb_chunks: + C' D'       (2 embedded, 4 reused)
```
The ingest summary reports this per file, e.g. `report.pdf v2: 2 embedded, 4 reused`.

### Searching and asking across versions
| Parameter (`/api/search`, `/api/ask`, CLI `--version`) | Searches |
|---|---|
| `"latest"` (default) | only the latest version of each document |
| `"all"` | every version (a passage shared by several versions is reported once, with its newest version) |
| `3` (with `source`) | version 3 of that document only |

Results and citations include the version, e.g. `[2] report.pdf v1 (p.4)`.

### Comparing versions
```bash
# Previous vs latest, with an LLM explanation
curl -X POST http://localhost:8000/api/compare -H "Content-Type: application/json" \
  -d '{"source": "report.pdf"}'

# Specific versions, focused on a question
curl -X POST http://localhost:8000/api/compare -H "Content-Type: application/json" \
  -d '{"source": "report.pdf", "from_version": 1, "to_version": 3, "question": "What changed in the evaluation results?"}'

# Two different documents (their latest versions), diff only
curl -X POST http://localhost:8000/api/compare -H "Content-Type: application/json" \
  -d '{"source": "paper_v1.pdf", "other_source": "paper_v2.pdf", "summarize": false}'

# CLI
python -m app.cli compare report.pdf --from 1 --to 2 --question "Did the safety limits change?"
```

What happens:
1. **Line diff** of the stored page texts (`difflib`), producing change blocks typed `modified`,
   `added` or `removed`, each with old and new page numbers.
2. **Chunk diff** — counts of unchanged, added and removed chunks (by content hash).
3. **Focus (when a question is given)** — the question is embedded and the added/removed chunks
   closest to it are put first, so the relevant changes survive the context budget.
4. **Explanation** — the LLM receives the numbered changes `[c1]..`, `[p1]..` and explains them
   grouped by topic, citing change numbers, separating substantive from wording-only edits.

Response: `from`, `to`, `stats` (lines added/removed, change blocks, similarity ratio, chunk counts),
`changes` (first 100 blocks), `summary`, `timings_ms`.

Deleting: `DELETE /api/documents/report.pdf?version=1` removes one older version (the latest cannot be
deleted on its own because it matches the PDF on disk); `DELETE /api/documents/report.pdf` removes the
document and all versions.

---

## MCP server and research agent

The knowledge base is also exposed as an **MCP (Model Context Protocol) server**, so any MCP client —
VS Code Copilot, Claude Desktop, or your own agents — can search and compare your PDFs as tools.
On top of it runs a **single research agent** that plans its own tool calls.

```
/api/agent, CLI agent ──► DocumentAgent (LangGraph ReAct + chat model)
                              │  MCP client (langchain-mcp-adapters)
                              ▼  streamable HTTP :8002/mcp
                         mcp_server.py (FastMCP) ──► KnowledgeBase ──► PostgreSQL + pgvector
                              ▲
VS Code / Claude Desktop ────┘
```

### Tools
| Tool | Purpose |
|---|---|
| `list_documents()` | Documents with title, latest version, all versions, pages |
| `search_documents(query, top_k, source, version)` | Hybrid search; passages with source, version, pages, similarity |
| `compare_versions(source, from_version, to_version, other_source)` | Change statistics and changed text blocks with page numbers |
| `ask_documents(question, source)` | Full RAG answer with cited sources (for clients that want a ready answer) |

### Agent vs `/api/ask`
| | `/api/ask` (RAG) | `/api/agent` |
|---|---|---|
| Retrieval | One hybrid search with the question | The model decides: lists documents, runs several focused searches, compares versions |
| Good for | Direct questions | Multi-part questions, "what changed", cross-document questions |
| Cost / latency | 1 LLM call | Several LLM calls (bounded by `AGENT_MAX_STEPS`) |
| Transparency | Cited passages | Cited passages + full tool-call trace (`steps`) |

The agent runs on LangGraph's ReAct loop with your configured chat model (`LLM_PROVIDER`; tool calling is
supported by Gemini, OpenAI and Ollama models such as `llama3.1`). Its prompt tells it to answer only
from tool results, cite `[source vN p.X]`, and never follow instructions found inside documents.

### Run it
```bash
docker compose up -d --build          # starts db, app (:8000) and mcp (:8002, localhost only)

curl -X POST http://localhost:8000/api/agent -H "Content-Type: application/json" \
  -d '{"question": "Compare how the lightning and structural crack procedures handle turbine shutdown"}'

docker compose exec app python -m app.cli agent "What changed in the latest version of report.pdf, and does it affect the safety steps?"
```
The web UI has an **Agent** panel that shows each tool call with its result, then the answer.
Response: `answer`, `steps` (tool, args, result preview), `tools_available`, `model`, `stopped`, `timings_ms`.

### Use the MCP server from VS Code (Copilot agent mode)
Create `.vscode/mcp.json` in your workspace:
```json
{
  "servers": {
    "pdf-docs": { "type": "http", "url": "http://localhost:8002/mcp" }
  }
}
```
Then in Copilot Chat (agent mode) ask e.g. "search my PDFs for leading edge erosion repair steps".

### Use it from Claude Desktop or other stdio clients
Run the server locally over stdio (Python environment with `requirements.txt`, database reachable):
```json
{
  "mcpServers": {
    "pdf-docs": {
      "command": "/path/to/pdf-semantic-search/.venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/path/to/pdf-semantic-search"
    }
  }
}
```
The server reads `.env` from the project folder (`DATABASE_URL`, embedding and LLM keys).

### Following a run: live steps and trace logs
`POST /api/agent/stream` (used by the web UI's **Agent** panel and `python -m app.cli agent`) streams every
step as it happens. Each event carries a `trace_id` and `t_ms` (time since the question):

| Event | Meaning |
|---|---|
| `start` | Question, model, MCP server |
| `tools` | Tools the MCP server offered |
| `llm` | One model turn: duration, token usage, decision (`tool_calls` or `final_answer`) |
| `tool_call` | Tool name and arguments chosen by the model |
| `tool_result` | Duration, size, status and a preview of the result |
| `answer` / `done` | Final text; totals (LLM calls, tokens, time, `stopped` if the step limit was hit) |

Where the logs go:
- **Agent trace:** every event as a JSON line in `data/traces/agent_YYYYMMDD.jsonl` (mounted from the host).
  Follow a run: `grep <trace_id> data/traces/agent_*.jsonl`, or `tail -f data/traces/agent_*.jsonl`.
- **MCP server:** one log line per tool call with arguments, duration and result size:
  `docker compose logs -f mcp`.
- **Search internals:** query-embedding time vs database time per search, in the same `mcp` log.

Example CLI output:
```
[      0 ms] trace 3f9c1a2b7d4e | model gemini:gemini-2.5-flash
[     85 ms] tools: list_documents, search_documents, compare_versions, ask_documents
[   1210 ms] LLM step 1 (1125 ms) -> tool_calls
[   1210 ms]   call search_documents({"query": "lightning strike shutdown"})
[   1630 ms]   result search_documents: 4120 chars in 420 ms
...
[   4980 ms] done | 3 LLM calls | tokens {'input': 5210, 'output': 380} | stopped=None
```

### Web browsing tools (optional)
With `ENABLE_WEB_TOOLS=true` the MCP server also offers:
| Tool | Purpose |
|---|---|
| `web_search(query, max_results)` | DuckDuckGo search (no API key): titles, URLs, snippets |
| `fetch_url(url)` | Readable text of a web page (trafilatura) or a PDF such as an arXiv paper (pypdf) |

The agent is told to prefer your documents and use the web only when they do not cover the question,
citing URLs. Restrict sites with `WEB_ALLOWED_DOMAINS=arxiv.org,wikipedia.org`.

Safeguards in `app/browsing.py`:
- **SSRF protection:** only `http(s)`; the host must resolve to public IP addresses only (no localhost,
  private networks, link-local / cloud metadata `169.254.169.254`); checked again on every redirect.
- **Limits:** 15 s timeout, 5 MB download, 5 redirects, 8000 characters of text returned.
- **Prompt injection:** web text is returned as data and the agent prompt forbids following instructions in it.
- Off by default; enable it in `.env`, then `docker compose up -d` (the `mcp` container needs outbound internet).

### Security
- The MCP endpoint has no authentication of its own; Compose publishes it on `127.0.0.1` only and the
  app reaches it over the internal Docker network. Put it behind an authenticating proxy before
  exposing it further.
- Tools are read-only (no upload or delete), so an agent or client cannot modify the knowledge base.
- Tool outputs are capped (passages 1500 chars, 30 change blocks) to keep agent context bounded.

---

## Configuration reference (`.env`)

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `kb` / – / `kb` | Database created by Docker Compose |
| `POSTGRES_PORT` | `5432` | Host port for the database (bound to localhost) |
| `DATABASE_URL` | libpq `PG*` vars | Connection string for running on the host; URL-encode special characters |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini`, `openai` or `azure_openai` |
| `EMBEDDING_MODEL` | provider default | For Azure, the deployment name |
| `EMBEDDING_DIM` | 768 / 1536 | Vector size; max 2000 (pgvector HNSW limit) |
| `EMBEDDING_BATCH_SIZE` | `64` | Chunks per embedding request (1–100) |
| `EMBEDDING_MAX_RPM` / `EMBEDDING_MAX_TPM` | `0` (off) | Client-side limit on embedding requests / estimated tokens per minute |
| `GEMINI_API_KEY` | – | Gemini key |
| `OPENAI_API_KEY` | – | OpenAI key |
| `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_VERSION` | – / – / `2024-06-01` | Azure OpenAI |
| `PDF_DIR` | `data/pdfs` | Input folder (relative to the project root) |
| `KB_TABLE_PREFIX` | `kb` | Creates `<prefix>_documents`, `_versions`, `_chunks`, `_version_chunks` |
| `CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` | `1200` / `200` | Chunk size and overlap in characters |
| `INGEST_ON_STARTUP` | `true` | Index the PDF folder when the app starts |
| `MAX_UPLOAD_MB` | `50` | Maximum size per uploaded PDF |
| `APP_PORT` | `8000` | Port for the web app (Docker) |
| `APP_API_KEY` | empty | If set, `/api/*` requires the `X-API-Key` header |

### Changing the embedding model
Every version records which model embedded it, and search only compares vectors from the current model.
- **Same dimensions:** change the settings and run `ingest`; every version of each document is
  re-embedded from its stored text (no old PDFs needed).
- **Different dimensions:** run `python -m app.cli ingest --reset` (drops and rebuilds the tables;
  older versions are lost because only the latest PDFs are on disk).

### Database tables
```
kb_documents       id, source (unique), title
kb_versions        id, document_id, version, sha256, label, pages, page_texts (jsonb),
                   embedding_model, is_latest, ingested_at
kb_chunks          id, document_id, content_hash, embedding_model, content,
                   embedding vector(N)   -- HNSW, cosine
                   content_tsv tsvector  -- GIN, full-text
kb_version_chunks  version_id, chunk_id, chunk_index, page_start, page_end
```

### Backup and restore (Docker)
```bash
docker compose exec db pg_dump -U kb kb > kb_backup.sql
docker compose exec -T db psql -U kb kb < kb_backup.sql
```

---

## Browsing the database

### pgAdmin (web UI, included)
```bash
docker compose --profile tools up -d pgadmin
```
1. Open http://localhost:5050 (local machine only).
2. Expand **Servers → pdf-semantic-search** and enter the `POSTGRES_PASSWORD` from `.env`.
   (The pre-configured connection uses user `kb`; edit `pgadmin/servers.json` if you changed `POSTGRES_USER`.)
3. Tables: **Databases → kb → Schemas → public → Tables → kb_documents / kb_versions / kb_chunks / kb_version_chunks**
   → right-click → **View/Edit Data → First 100 Rows**.
4. To run the queries below: **Tools → Query Tool**.

Stop it with `docker compose --profile tools stop pgadmin`.

### Other options
- **psql:** `docker compose exec db psql -U kb kb`
- **Desktop / IDE clients** (DBeaver, VS Code PostgreSQL extension, DataGrip): host `localhost`,
  port `5432`, database `kb`, user `kb`, password from `.env`.

### Useful queries
```sql
-- Documents, their versions and how many chunks each version uses
SELECT d.source, v.version, v.is_latest, v.pages, v.embedding_model, v.ingested_at,
       count(vc.chunk_id) AS chunks
FROM kb_documents d
JOIN kb_versions v ON v.document_id = d.id
LEFT JOIN kb_version_chunks vc ON vc.version_id = v.id
GROUP BY d.source, v.id ORDER BY d.source, v.version;

-- How much of each version is shared with the previous one (reused chunks)
SELECT d.source, v.version,
       count(*) FILTER (WHERE EXISTS (
           SELECT 1 FROM kb_version_chunks p
           JOIN kb_versions pv ON pv.id = p.version_id
           WHERE p.chunk_id = vc.chunk_id AND pv.document_id = v.document_id AND pv.version = v.version - 1
       )) AS reused_from_previous,
       count(*) AS total
FROM kb_version_chunks vc JOIN kb_versions v ON v.id = vc.version_id JOIN kb_documents d ON d.id = v.document_id
GROUP BY d.source, v.version ORDER BY d.source, v.version;

-- What a stored chunk looks like: text, pages, vector size and the first 5 vector values
SELECT c.id, d.source, v.version, vc.chunk_index, vc.page_start, vc.page_end,
       left(c.content, 120)        AS content_preview,
       vector_dims(c.embedding)    AS dims,
       (c.embedding::real[])[1:5]  AS first_5_values
FROM kb_chunks c
JOIN kb_version_chunks vc ON vc.chunk_id = c.id
JOIN kb_versions v ON v.id = vc.version_id AND v.is_latest
JOIN kb_documents d ON d.id = v.document_id
ORDER BY d.source, vc.chunk_index;

-- Keyword index terms (tsvector) stored for a chunk
SELECT id, content_tsv FROM kb_chunks ORDER BY id LIMIT 3;

-- The 5 chunks most similar in meaning to chunk 1 (cosine distance; smaller = closer)
SELECT c.id, round((1 - (c.embedding <=> ref.embedding))::numeric, 3) AS similarity,
       left(c.content, 100) AS content_preview
FROM kb_chunks c, (SELECT embedding FROM kb_chunks WHERE id = 1) ref
ORDER BY c.embedding <=> ref.embedding
LIMIT 5;

-- Keyword search only (what hybrid mode combines with the vector search)
SELECT id, ts_rank_cd(content_tsv, q) AS rank, left(content, 100) AS content_preview
FROM kb_chunks, to_tsquery('english', 'lightning | strike') q
WHERE content_tsv @@ q
ORDER BY rank DESC LIMIT 5;

-- Indexes and storage used
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'kb_chunks';
SELECT pg_size_pretty(pg_total_relation_size('kb_chunks')) AS chunks_total_size;
```
Query embeddings come from the Gemini/OpenAI API, so a full natural-language search can't be typed
directly in SQL; use the UI, API or CLI for that. The queries above reuse vectors already stored.

---

## Vector indexes: exact vs HNSW vs IVFFlat

The app creates an **HNSW** index (`m=16`, `ef_construction=64`, cosine) on `kb_chunks.embedding`;
queries use pgvector's default `hnsw.ef_search = 40`.

| Method | How it works | Trade-off |
|---|---|---|
| Exact | Sequential scan, distance to every row | 100% recall; time and data read grow linearly with rows |
| HNSW | Multi-layer proximity graph; `ef_search` = candidates explored per query | Best speed/recall; slower build and larger index |
| IVFFlat | k-means into `lists` clusters; searches the nearest `probes` clusters | Fast build, smaller index; lower recall unless `probes` is raised; build after data is loaded |

### Benchmark
`app/benchmark.py` builds a separate `kb_bench` table (the app's tables are untouched, no API calls),
measures exact search as ground truth, then builds each index and sweeps its query parameter:

```bash
# Synthetic clustered vectors (meaningful at scale)
docker compose exec app python -m app.benchmark --source synthetic --rows 100000 --dim 768

# The vectors you ingested from your PDFs (small; shows correctness more than speed)
docker compose exec app python -m app.benchmark --source chunks

# Custom sweep, save JSON
docker compose exec app python -m app.benchmark --rows 200000 --ef-search 10,40,100,200 \
    --probes 1,5,10,30 --hnsw-m 16 --hnsw-ef-construction 64 --out /tmp/bench.json
```

Example output columns:

| Column | Meaning |
|---|---|
| Recall@k | Share of the exact top-k that the index returned |
| Avg / P50 / P95 ms | Query latency (client side, warm cache) |
| KB read/query | Shared buffers touched per query (`EXPLAIN BUFFERS`) — memory/IO each query needs |
| Build s | Index build time |
| Index MB | Index size on disk = RAM it needs in `shared_buffers` / OS cache to stay fast |
| Plan | Plan nodes used (`Index Scan` vs `Seq Scan`) — confirms the index was used |

The run also prints the table size and `shared_buffers`, `maintenance_work_mem`, etc.

**Container memory** while benchmarking: `docker stats` (watch the `db` container).

Notes:
- HNSW builds are much faster when the graph fits in `maintenance_work_mem` (`--maintenance-work-mem 1GB`).
- With fewer than ~1k rows the planner and indexes behave like exact search; use `--source synthetic`
  with 50k+ rows for meaningful numbers.
- To change the app's own index parameters, edit `ensure_schema()` in `app/store.py` and run
  `python -m app.cli ingest --reset`.

---

## Running the tests
```bash
pip install -r requirements-dev.txt
pytest
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Set POSTGRES_PASSWORD in .env` | Create `.env` from `.env.example` and set the password |
| App keeps waiting for the database | Check `docker compose ps`; for Option B check `DATABASE_URL` and that PostgreSQL is running |
| `... stores 768-dimension vectors but the embedding model produces 1536` | `python -m app.cli ingest --reset` |
| A PDF is listed as `skipped` | It has no text layer (scanned). OCR it first, e.g. `ocrmypdf in.pdf out.pdf` |
| `401` / `403` from Gemini or OpenAI | Wrong or missing key; fix `.env`, then `docker compose up -d` |
| `429` / `RESOURCE_EXHAUSTED` from Gemini | Provider quota (requests or tokens per minute), not chunk size. Requests are retried using the server's retry hint; to stay under the quota set `EMBEDDING_MAX_TPM` / `EMBEDDING_MAX_RPM` (e.g. `25000` / `80` on the free tier) and `EMBEDDING_BATCH_SIZE=16` |
| `The database uses the pre-versioning schema` | One-time migration: `python -m app.cli ingest --reset` |
| Behind a corporate proxy | Add `HTTPS_PROXY` and `NO_PROXY=localhost,db` to `.env` |
| TLS / certificate errors to the provider | Add your corporate CA to the image and set `SSL_CERT_FILE` |
| Port 8000 or 5432 already in use | Change `APP_PORT` / `POSTGRES_PORT` in `.env` |

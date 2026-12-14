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
   re-embedded, and PDFs removed from the folder are removed from the index.

```
            ┌───────────── ingest ─────────────┐
PDFs ──► page text ──► chunks ──► embeddings ──► PostgreSQL + pgvector
                                                    ▲
question ──► query embedding ──► hybrid search ─────┘ ──► top passages (file, pages, score)
```

### Ways to use it
| Interface | How |
|---|---|
| Web UI | http://localhost:8000 — search, upload, re-scan, delete |
| REST API | `/api/search`, `/api/documents`, `/api/ingest` — Swagger at http://localhost:8000/docs |
| CLI | `python -m app.cli ingest \| search \| docs` |

### Project layout
```
pdf-semantic-search/
├── app/
│   ├── api.py          FastAPI app (web UI + REST API)
│   ├── cli.py          command line: ingest / search / docs
│   ├── service.py      ingestion, upload handling, search orchestration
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
| `GEMINI_API_KEY` | – | Gemini key |
| `OPENAI_API_KEY` | – | OpenAI key |
| `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_VERSION` | – / – / `2024-06-01` | Azure OpenAI |
| `PDF_DIR` | `data/pdfs` | Input folder (relative to the project root) |
| `KB_TABLE_PREFIX` | `kb` | Creates `<prefix>_documents` and `<prefix>_chunks` |
| `CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` | `1200` / `200` | Chunk size and overlap in characters |
| `INGEST_ON_STARTUP` | `true` | Index the PDF folder when the app starts |
| `MAX_UPLOAD_MB` | `50` | Maximum size per uploaded PDF |
| `APP_PORT` | `8000` | Port for the web app (Docker) |
| `APP_API_KEY` | empty | If set, `/api/*` requires the `X-API-Key` header |

### Changing the embedding model
Every document records which model embedded it, and search only compares vectors from the current model.
- **Same dimensions:** change the settings and run `ingest`; affected PDFs are re-embedded.
- **Different dimensions:** run `python -m app.cli ingest --reset` (drops and rebuilds the tables).

### Database tables
```
kb_documents  id, source (unique), sha256, title, pages, embedding_model, ingested_at
kb_chunks     id, document_id → kb_documents (ON DELETE CASCADE), chunk_index,
              page_start, page_end, content,
              embedding vector(N)   -- HNSW, cosine
              content_tsv tsvector  -- GIN, full-text
```

### Backup and restore (Docker)
```bash
docker compose exec db pg_dump -U kb kb > kb_backup.sql
docker compose exec -T db psql -U kb kb < kb_backup.sql
```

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
| `429` rate-limit errors | Lower `EMBEDDING_BATCH_SIZE`; requests are retried with backoff |
| Behind a corporate proxy | Add `HTTPS_PROXY` and `NO_PROXY=localhost,db` to `.env` |
| TLS / certificate errors to the provider | Add your corporate CA to the image and set `SSL_CERT_FILE` |
| Port 8000 or 5432 already in use | Change `APP_PORT` / `POSTGRES_PORT` in `.env` |

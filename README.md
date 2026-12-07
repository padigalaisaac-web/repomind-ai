# RepoMind-AI

Grounded codebase Q&A and hybrid retrieval evaluation platform built with **FastAPI**, **PostgreSQL (`pgvector` + `tsvector` RRF)**, **Redis**, **Gemini / OpenAI**, and **Next.js (App Router, TypeScript, Tailwind CSS)**.

## Status
- **Repository**: `https://github.com/padigalaisaac-web/repomind-ai`
- **Live Demo URL**: *Not deployed yet — free-tier deployment configs (`render.yaml`, `backend/Dockerfile`, `CORS_ORIGINS`, Neon/Supabase `sslmode` normalization) are ready; see the [Free-Tier Deployment Guide](#free-tier-deployment-guide) below.*
- **Demo GIF**: *Not recorded yet — verified locally on `http://localhost:3000` with live Gemini (`gemini-3.5-flash-lite`) tool calling, SSE streaming, clickable `[file_path:start-end]` snippet viewer, 429 rate-limit handling, and `/evals` dashboard.*

## Architecture

```mermaid
flowchart LR
    User["User Browser (Next.js App Router)"]
    FE_Chat["/ Workspace (Ingest + SSE Chat + Code Viewer)"]
    FE_Evals["/evals (Vector-Only vs Hybrid RRF Table)"]
    API["FastAPI Backend (/ingest, /chat SSE, /files/range, /evals)"]
    RL["Redis Rate Limiter (per-IP 429)"]
    Cache["Redis Query Cache (TTL 3600s)"]
    Agent["Bounded Tool Loop (max_steps = 4)"]
    Tools["Tools: semantic_search · exact_symbol_grep · fetch_file_range"]
    LLM["Gemini / OpenAI-Compatible LLM"]
    DB["PostgreSQL + pgvector (HNSW vector(768) + GIN tsvector)"]

    User --> FE_Chat
    User --> FE_Evals
    FE_Chat --> API
    FE_Evals --> API
    API --> RL
    API --> Cache
    API --> Agent
    Agent --> LLM
    Agent --> Tools
    Tools --> DB
```

### Key Technical Choices
- **Schema & Indexes** ([schema.sql](backend/app/db/schema.sql), [chunk.py](backend/app/models/chunk.py)): `chunks` table with `file_path`, `start_line`, `end_line`, `symbol_name`, `content`, `embedding vector(768)` (`HNSW`, `vector_cosine_ops`), and generated stored `tsv tsvector` (`GIN`).
- **AST & Markdown Chunking** ([chunker.py](backend/app/services/chunker.py)): Splits `.py` files via Python's `ast` module by top-level function/class/method with exact 1-indexed line bounds (and `SyntaxError` fallback), and splits Markdown by ATX headings while ignoring `#` inside fenced code blocks.
- **Hybrid Search with RRF** ([retriever.py](backend/app/services/retriever.py)): Supports `vector_only` (pgvector cosine distance) and `hybrid_rrf` (pgvector + OR-expanded `websearch_to_tsquery` + `ts_rank_cd` merged via Reciprocal Rank Fusion, `k = 60`).
- **Bounded Agent & Guardrails** ([loop.py](backend/app/agent/loop.py), [chat.py](backend/app/api/chat.py)): Strictly caps tool turns at `max_steps = 4`, validates `[file_path:start-end]` citations against observed tool outputs (stripping ungrounded citations and expanding comma-grouped citations), caches answers in Redis for 1 hour, and enforces per-IP rate limits.

## Retrieval Benchmark (`evals/run_eval.py`)

Measured locally against PostgreSQL (`pgvector` 0.8.7, 224 chunks across 40 files in this repository) on the 30 technical questions in [evals/dataset.json](evals/dataset.json) (`top_k = 5`, `rrf_k = 60`, `EMBEDDING_PROVIDER=deterministic`):

| Mode | Recall@1 | Recall@5 | MRR | Avg Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` (pgvector cosine) | 33.3% | 66.7% | 0.4606 | 1.27 ms | 1.98 ms |
| `hybrid_rrf` (pgvector + tsvector RRF) | **46.7%** | **86.7%** | **0.6300** | 3.21 ms | 4.30 ms |

- **Notes on the numbers**: These metrics use the offline `deterministic` 768-d embedder (not paid cloud embeddings); 4 of 30 queries missed top-5 in `hybrid_rrf` (`schema.sql` DDL, `exact_symbol_grep`, `frontend/src/lib/api.ts`, `CodeSnippetPanel.tsx`).
- **Reproduce**:
  ```powershell
  docker run --rm --network repomind-ai_default -e PYTHONPATH=/app `
    -e DATABASE_URL=postgresql+asyncpg://repomind:repomind@postgres:5432/repomind `
    -e EMBEDDING_PROVIDER=deterministic `
    -v "${PWD}/evals:/evals:ro" -v "${PWD}:/workspace_repo:ro" `
    repomind-backend python /evals/run_eval.py --ingest /workspace_repo
  ```

## Local Setup

1. **Start Postgres (`pgvector`) & Redis**:
   ```powershell
   docker compose up -d --wait
   ```
2. **Configure `.env`**:
   Copy [.env.example](.env.example) to `.env` and set your `LLM_API_KEY` (for example, a free Google AI Studio key with `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`, `LLM_MODEL=gemini-3.5-flash-lite`, or keep `LLM_PROVIDER=local_grounded` for offline mode).
3. **Run Backend**:
   ```powershell
   docker build -t repomind-backend ./backend
   docker run --rm --name repomind-api --network repomind-ai_default -p 8000:8000 `
     --env-file .env -e DATABASE_URL=postgresql+asyncpg://repomind:repomind@postgres:5432/repomind `
     -e REDIS_URL=redis://redis:6379/0 -v "${PWD}:/workspace_repo:ro" repomind-backend
   ```
4. **Run Frontend**:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
5. **Run CI Checks Locally**:
   ```powershell
   docker run --rm -v "${PWD}/evals:/evals:ro" repomind-backend sh -c "pytest -v && ruff check --ignore EXE002 . /evals/run_eval.py"
   cd frontend; npm run typecheck; npm run build
   ```

## Free-Tier Deployment Guide

1. **Database (Neon or Supabase)**:
   - Create a free PostgreSQL database and run [backend/app/db/schema.sql](backend/app/db/schema.sql) (enables `pgvector`, creates `chunks`, `HNSW`, and `GIN` indexes).
   - Paste the connection string into `DATABASE_URL` (`postgresql://...?sslmode=require` is automatically normalized for `asyncpg` in [db.py](backend/app/core/db.py)).
2. **Cache (Upstash Redis)**:
   - Create a free Upstash Redis database and copy its `rediss://...` URL into `REDIS_URL`.
3. **Backend (Render via [render.yaml](render.yaml) or GCP Cloud Run via [backend/Dockerfile](backend/Dockerfile))**:
   - Deploy `backend/` as a Docker web service (listens on `$PORT`).
   - Set env vars: `DATABASE_URL`, `REDIS_URL`, `EMBEDDING_PROVIDER=deterministic`, `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`, `LLM_MODEL=gemini-3.5-flash-lite`, `LLM_API_KEY`, and `CORS_ORIGINS=https://<your-app>.vercel.app`.
4. **Frontend (Vercel)**:
   - Import the repository in Vercel with Root Directory set to `frontend`.
   - Set `NEXT_PUBLIC_API_URL=https://<your-backend-url>` and deploy.

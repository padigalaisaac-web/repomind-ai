# RepoMind-AI

Codebase Q&A and retrieval evaluation platform powered by PostgreSQL (`pgvector` + `tsvector`), Redis, FastAPI, and Next.js.

## Architecture Decisions
- **Database**: PostgreSQL 16 (`pgvector/pgvector:pg16`) with a single `chunks` table storing `file_path`, `start_line`, `end_line`, `symbol_name`, `content`, `embedding vector(768)` (`HNSW` cosine index), and generated stored `tsv tsvector` (`GIN` index).
- **Chunking**: Python files split by top-level functions, classes, and methods using `ast`; Markdown files split by ATX headings while ignoring fenced code blocks.
- **Hybrid Retrieval**: Combines pgvector cosine distance (`vector_only`) and PostgreSQL `websearch_to_tsquery` + `ts_rank_cd` using Reciprocal Rank Fusion (`hybrid_rrf`, `k = 60`).
- **Agent & Guardrails**: Bounded tool-calling loop (`max_steps = 4`) across `semantic_search`, `exact_symbol_grep`, and `fetch_file_range`, strict `[file_path:start-end]` citation validation, Redis 1-hour query caching, and Redis per-IP rate limiting.
- **Frontend**: Next.js (App Router, TypeScript, Tailwind CSS) with `/` (repo ingest, SSE streaming chat, clickable snippet viewer) and `/evals` (Vector-Only vs Hybrid RRF metrics dashboard).

## Quick Start

1. **Start Postgres & Redis**:
   ```powershell
   docker compose up -d --wait
   ```
2. **Configure environment**:
   Edit `.env` (copied from `.env.example`). Add your `LLM_API_KEY` and set `LLM_PROVIDER=openai` to use Gemini or OpenAI, or keep `LLM_PROVIDER=local_grounded` for offline mode.
3. **Run Backend**:
   ```powershell
   docker build -t repomind-backend ./backend
   docker run --rm --name repomind-api --network repomind-ai_default -p 8000:8000 --env-file .env -e DATABASE_URL=postgresql+asyncpg://repomind:repomind@postgres:5432/repomind -e REDIS_URL=redis://redis:6379/0 -v "${PWD}:/workspace_repo:ro" repomind-backend
   ```
4. **Run Frontend**:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
5. **Run Tests & Evaluation**:
   ```powershell
   docker run --rm repomind-backend sh -c "pytest -v && ruff check --ignore EXE002 ."
   docker run --rm --network repomind-ai_default -e DATABASE_URL=postgresql+asyncpg://repomind:repomind@postgres:5432/repomind -e EMBEDDING_PROVIDER=deterministic -v "${PWD}/evals:/evals:ro" repomind-backend python /evals/run_eval.py
   ```

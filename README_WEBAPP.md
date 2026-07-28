# ODEE PDF → Questions → Excel — Web App

React/Next.js frontend + FastAPI backend that reuses the tested Python pipeline.

## Architecture

```
frontend/ (Next.js 16, React 19, Tailwind v4)   →   backend/main.py (FastAPI)
   upload a PDF, show table, download Excel        /api/extract_tsv, /api/export_tsv
                                                              │
                                                    pipeline/tsv_extractor.py
                                                    (PDF text → OpenAI → strict 17-col TSV)
```

The frontend never runs Python; it calls the FastAPI backend, which drives
`pipeline/tsv_extractor.py`.

The separate batch pipeline (`pipeline/orchestrator.py` — ingest → extract →
normalize → validate → gate → upsert, backed by Postgres) is fully implemented
and tested but is **not** wired into this web app yet. See the deployment plan's
Phase 6.

## Run

Two processes. From the repo root:

**1. Backend (port 8000):**
```bash
cd c:\Users\sadhu\OneDrive\Desktop\odee-pipeline
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

```

**2. Frontend (port 3000):**
```bash
cd frontend
npm run dev
```

Open http://localhost:3000. The frontend reads the API base from
`frontend/.env.local` (`NEXT_PUBLIC_API_BASE=http://localhost:8000`).

## Use

1. Upload a chapter PDF containing that chapter's **questions and answers**.
2. Pick the level (SSLC / 1st PUC / 2nd PUC), subject, chapter name, and
   question selection.
3. Choose an extraction mode:
   - **Maximum** — parallel page-section requests across all configured keys. More questions, correct
     mark order. Recommended, and the only mode that handles a whole textbook.
   - **Fast** — fans out one request per mark band in parallel. Quicker, but may
     return fewer rows.
4. Click **Extract to TSV** → review the table → download **.xlsx** or **.tsv**.

An OpenAI API key is required — the enrichment and answer-matching cannot run
offline. In production the key lives in the server's `OPENAI_API_KEY` env var,
so users never supply one.

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/api/health` | none | liveness probe |
| GET | `/api/config` | none | level / subject / model presets for the form |
| POST | `/api/extract_tsv` | password | multipart PDF upload + params → TSV rows JSON |
| POST | `/api/export_tsv` | password | TSV string → `.xlsx` download |

## Notes

- No database is touched. Nothing is written to Supabase.
- Illegal control characters in PDF text are stripped before Excel export.
- Production build: `cd frontend && npm run build && npm start`; run the backend
  with a production ASGI server and tighten CORS `allow_origins` to the frontend
  origin in `backend/main.py`.

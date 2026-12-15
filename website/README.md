# Autonomous Data Analyst with Self-Healing Agentic AI

An AI-powered data analysis platform. Upload CSV or Excel datasets and an
agentic pipeline automatically plans and performs data cleaning, exploratory
data analysis, interactive visualization, anomaly detection, optional
forecasting and downloadable report generation — with a **real self-healing
mechanism** that detects failures, retrieves relevant context via FAISS, and
attempts bounded, validated recovery.

```
website/
├── frontend/   Next.js + React + TypeScript dashboard (Plotly charts)
├── backend/    FastAPI + pandas/scikit-learn + LangChain/FAISS + Groq (optional)
└── samples/    Sample CSV and Excel datasets for testing
```

## Architecture

- **Frontend** — a responsive dashboard (landing page, upload, preview, and
  per-agent sections) that talks to the backend through a configurable
  `NEXT_PUBLIC_API_URL`.
- **Backend** — a modular FastAPI service with agents for planning, cleaning,
  EDA, visualization, anomaly detection, forecasting and self-healing,
  orchestrated by a single pipeline and tracked as persistent jobs.
- **RAG / Self-healing** — a curated knowledge base is embedded
  (`sentence-transformers/all-MiniLM-L6-v2`, with a deterministic TF-IDF
  fallback) and indexed into FAISS. On failure, the self-healing agent retrieves
  context, selects a *predefined* fix (optionally refined by Groq/Llama),
  validates it, and retries a bounded number of times.

The application is fully functional **without** an LLM key — it falls back to
deterministic logic and reports the LLM's status honestly.

## Prerequisites

- Python 3.10–3.12 (3.11 recommended)
- Node.js 18+ and npm

## 1. Start the backend

```powershell
cd website/backend

# Create and use the virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# (Optional) configure Groq — copy and edit .env
Copy-Item .env.example .env

# Run the server
python -m uvicorn app.main:app --reload --port 8000
```

> If PowerShell activation is restricted, invoke the interpreter directly:
> `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`. Do **not**
> weaken system execution policies just to activate the venv.

Backend is served at http://localhost:8000 with interactive docs at
`/docs` and a health check at `/api/health`.

## 2. Start the frontend

```powershell
cd website/frontend
npm install

# (Optional) point the frontend at a different backend
Copy-Item .env.example .env.local

npm run dev
```

The dashboard is served at http://localhost:3000.

## 3. Try it end-to-end

Sample files are provided in `website/samples/`:

- `sales_data.csv` — a time series with a duplicate row, a missing value and an
  outlier (triggers cleaning, anomaly detection and forecasting).
- `customers.xlsx` — tabular Excel data (triggers cleaning, EDA and charts).

Open http://localhost:3000/dashboard, upload a sample, then click **Run
analysis**.

## Configuration

### Backend (`.env`)

| Variable | Description | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Groq API key (optional) | *(empty)* |
| `GROQ_MODEL` | Groq chat model | `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | Sentence-transformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDING_MODE` | `auto` (sentence-transformers with TF-IDF fallback) or `tfidf` | `auto` |
| `DATA_DIR` | Storage for datasets/jobs/reports | `./data` |
| `MAX_HEALING_ATTEMPTS` | Bounded self-healing retries | `3` |
| `CORS_ORIGINS` | Allowed frontend origins | `http://localhost:3000` |

### Frontend (`.env.local`)

| Variable | Description | Default |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | Backend base URL (no slash) | `http://localhost:8000` |
| `NEXT_PUBLIC_POLL_INTERVAL_MS` | Job polling interval (ms) | `1500` |

## Tests

```powershell
cd website/backend
.\.venv\Scripts\python.exe -m pytest -q
```

The suite runs fully offline (TF-IDF embedding fallback, no LLM) and covers
CSV/Excel loading, invalid files, cleaning, EDA, anomaly detection, API
endpoints, self-healing retry limits and report generation.

## Security

The self-healing agent **never executes generated code**. Corrections are
restricted to the audited, predefined operation registry in
`backend/app/agents/operations.py`; LLM output only selects *which* fix to
apply and is validated before use. The original dataset is preserved during all
recovery attempts, retries are bounded, and API errors never leak tracebacks or
secrets.

## Troubleshooting

- **`Activate.ps1` blocked** — use `.\.venv\Scripts\python.exe` directly for
  `pip`, `pytest` and `uvicorn` commands.
- **Port already in use** — change `--port` for uvicorn and set
  `NEXT_PUBLIC_API_URL` accordingly.
- **Frontend can't reach the backend** — confirm the backend is running and that
  `NEXT_PUBLIC_API_URL` matches (CORS is configured for `http://localhost:3000`).
- **LLM shows "offline"** — that is expected without `GROQ_API_KEY`; the
  platform works deterministically.
- **Embedding model download is slow/fails** — set `EMBEDDING_MODE=tfidf` to use
  the offline fallback.

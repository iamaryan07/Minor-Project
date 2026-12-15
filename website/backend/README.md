# Autonomous Data Analyst — Backend

FastAPI backend for the Autonomous Data Analyst platform. It implements an
agentic pipeline (planning → cleaning → EDA → visualization → anomaly detection
→ forecasting → report generation) with a genuine **self-healing** mechanism
that recovers from failures using FAISS retrieval and bounded, validated
corrections.

## Stack

- **FastAPI** + **Uvicorn**
- **pandas**, **NumPy**, **SciPy**, **scikit-learn**
- **LangChain** (Groq chat model) + **FAISS** + **sentence-transformers** for RAG
- **ReportLab** + **Matplotlib** for PDF/CSV reports

## Setup

```powershell
cd website/backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # or use .\.venv\Scripts\python.exe directly
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Python 3.11 is recommended for the ML stack (torch / faiss / scikit-learn).
> If `py -3.11` is unavailable, any Python 3.10–3.12 works.

## Configuration

Copy `.env.example` to `.env` and fill in values. The application works
**without** a Groq key using deterministic fallbacks; LLM features report
themselves as unavailable honestly.

| Variable | Description | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Groq API key (optional) | *(empty)* |
| `GROQ_MODEL` | Groq chat model | `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | Sentence-transformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDING_MODE` | `auto` or `tfidf` (offline fallback) | `auto` |
| `DATA_DIR` | Storage for datasets/jobs/reports | `./data` |
| `MAX_HEALING_ATTEMPTS` | Bounded self-healing retries | `3` |
| `CORS_ORIGINS` | Allowed frontend origins | `http://localhost:3000` |

## Run

```powershell
cd website/backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Interactive API docs: http://localhost:8000/docs · Health: http://localhost:8000/api/health

## Tests

```powershell
cd website/backend
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite runs fully offline (TF-IDF embedding fallback, no LLM).

## Security note

The self-healing agent **never executes generated code**. Corrections are
restricted to the audited, predefined operation registry in
`app/agents/operations.py`; LLM output only selects *which* fix to apply and is
validated before use. The original dataset is always preserved.

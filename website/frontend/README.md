# Autonomous Data Analyst — Frontend

A responsive Next.js dashboard for the Autonomous Data Analyst platform. It
uploads datasets, previews them, runs the analysis pipeline, renders
interactive Plotly charts, surfaces the self-healing log, and provides
downloadable reports.

## Stack

- **Next.js 15** (App Router) + **React 19** + **TypeScript**
- **Plotly.js** for interactive charts (loaded client-side)

## Getting started

```bash
# 1. Install dependencies
npm install

# 2. Configure the backend URL (copy and edit)
cp .env.example .env.local
#   -> set NEXT_PUBLIC_API_URL to your FastAPI server (default http://localhost:8000)

# 3. Run the development server
npm run dev
```

The dashboard is served at http://localhost:3000 and expects the FastAPI
backend to be running (see `../backend/README.md`).

## Configuration

| Variable                     | Description                                 | Default                |
| ---------------------------- | ------------------------------------------- | ---------------------- |
| `NEXT_PUBLIC_API_URL`        | Base URL of the FastAPI backend (no slash)  | `http://localhost:8000` |
| `NEXT_PUBLIC_POLL_INTERVAL_MS` | Job-status polling interval (ms)          | `1500`                 |

The backend address is never hardcoded — always configure it through
`NEXT_PUBLIC_API_URL`.

## Production build

```bash
npm run build
npm start
```

// Configurable API client. The backend base URL is provided via
// NEXT_PUBLIC_API_URL so it is never hardcoded in the application code.

export const API_BASE_URL: string =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export const POLL_INTERVAL_MS: number = Number(
  process.env.NEXT_PUBLIC_POLL_INTERVAL_MS || 1500,
);

export class ApiError extends Error {
  status: number;
  detail: Record<string, unknown> | string;

  constructor(status: number, detail: Record<string, unknown> | string) {
    const message =
      typeof detail === "string"
        ? detail
        : ((detail as Record<string, unknown>).message as string) || `Request failed (${status})`;
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    // Network-level failure (server down, wrong port, CORS blocked, ...).
    throw new ApiError(
      0,
      `Cannot reach the backend at ${API_BASE_URL}. Is the FastAPI server ` +
        `running (uvicorn app.main:app --reload)? Check that NEXT_PUBLIC_API_URL ` +
        `matches the port shown in the uvicorn startup log.`,
    );
  }
  if (!response.ok) {
    let detail: Record<string, unknown> | string = response.statusText;
    try {
      detail = (await response.json()) as Record<string, unknown>;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Record<string, unknown>>("/api/health"),

  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ dataset_id: string; filename: string; profile: import("./types").DatasetProfile }>(
      "/api/datasets/upload",
      { method: "POST", body: form },
    );
  },

  listDatasets: () =>
    request<{ count: number; datasets: import("./types").DatasetSummary[] }>("/api/datasets"),

  getDataset: (id: string) =>
    request<import("./types").DatasetMeta>(`/api/datasets/${id}`),

  deleteDataset: (id: string) =>
    request<{ deleted: string }>(`/api/datasets/${id}`, { method: "DELETE" }),

  startAnalysis: (datasetId: string, objective: string) =>
    request<{ job_id: string; status: import("./types").Job }>(
      `/api/datasets/${datasetId}/analyze`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ objective }) },
    ),

  getJob: (jobId: string) => request<import("./types").Job>(`/api/jobs/${jobId}`),

  listJobs: () => request<{ count: number; jobs: import("./types").Job[] }>("/api/jobs"),

  reportFiles: (jobId: string) =>
    request<{ job_id: string; files: import("./types").ReportFile[] }>(
      `/api/jobs/${jobId}/report/files`,
    ),

  reportDownloadUrl: (jobId: string, fileName: string) =>
    `${API_BASE_URL}/api/jobs/${jobId}/report/download?file=${encodeURIComponent(fileName)}`,
};

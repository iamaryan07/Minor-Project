"""API endpoint and error-response tests."""

from __future__ import annotations

import io
import time

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _upload(client, filename, content: bytes, content_type="application/octet-stream"):
    return client.post(
        "/api/datasets/upload",
        files={"file": (filename, content, content_type)},
    )


def _poll_job(client, job_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "llm" in body
    assert "rag" in body


def test_health_alias_does_not_404():
    # A plain GET /health must not return 404 (canonical endpoint is /api/health).
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_csv_and_profile():
    r = _upload(client, "data.csv", b"a,b,c\n1,2,3\n4,5,6\n", "text/csv")
    assert r.status_code == 200
    body = r.json()
    assert body["dataset_id"]
    assert body["profile"]["rows"] == 2
    assert body["profile"]["columns"] == 3


def test_upload_excel():
    buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_excel(buf, index=False)
    r = _upload(client, "data.xlsx", buf.getvalue())
    assert r.status_code == 200
    assert r.json()["profile"]["rows"] == 2


def test_upload_invalid_type():
    r = _upload(client, "data.pdf", b"%PDF fake")
    assert r.status_code == 415


def test_upload_empty_dataset():
    r = _upload(client, "empty.csv", b"a,b,c\n", "text/csv")
    assert r.status_code == 422


def test_list_datasets():
    r = client.get("/api/datasets")
    assert r.status_code == 200
    assert "datasets" in r.json()


def test_get_missing_dataset_404():
    r = client.get("/api/datasets/does-not-exist")
    assert r.status_code == 404


def test_get_missing_job_404():
    r = client.get("/api/jobs/does-not-exist")
    assert r.status_code == 404


def test_full_analysis_flow():
    csv = (
        "date,sales,category\n"
        + "\n".join(
            f"2024-01-{i:02d},{100 + i * 3},{'A' if i % 2 else 'B'}"
            for i in range(1, 20)
        )
    )
    up = _upload(client, "sales.csv", csv.encode(), "text/csv")
    assert up.status_code == 200
    dataset_id = up.json()["dataset_id"]

    r = client.post(f"/api/datasets/{dataset_id}/analyze", json={"objective": "Find sales trends"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]

    job = _poll_job(client, job_id)
    assert job["status"] == "completed", job.get("error")
    result = job["result"]
    assert result["dataset_id"] == dataset_id
    assert result["cleaning"] is not None
    assert result["eda"] is not None
    assert result["charts"]
    assert result["anomaly"] is not None
    assert result["forecast"]["applicable"] is True
    assert result["report"]["generated"] is True


def test_analysis_on_missing_dataset():
    r = client.post("/api/datasets/nope/analyze", json={"objective": ""})
    assert r.status_code == 404


def test_report_files_and_download():
    csv = "a,b\n1,2\n3,4\n5,6\n7,8\n9,10\n"
    up = _upload(client, "small.csv", csv.encode(), "text/csv")
    dataset_id = up.json()["dataset_id"]
    job_id = client.post(f"/api/datasets/{dataset_id}/analyze", json={}).json()["job_id"]
    job = _poll_job(client, job_id)
    assert job["status"] == "completed"

    r = client.get(f"/api/jobs/{job_id}/report/files")
    assert r.status_code == 200
    files = r.json()["files"]
    assert any(f["name"] == "report.pdf" for f in files)

    r = client.get(f"/api/jobs/{job_id}/report/download", params={"file": "report.pdf"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")


def test_report_download_rejects_unknown_file():
    csv = "a,b\n1,2\n3,4\n5,6\n7,8\n"
    up = _upload(client, "tiny.csv", csv.encode(), "text/csv")
    dataset_id = up.json()["dataset_id"]
    job_id = client.post(f"/api/datasets/{dataset_id}/analyze", json={}).json()["job_id"]
    _poll_job(client, job_id)
    r = client.get(f"/api/jobs/{job_id}/report/download", params={"file": "../../etc/passwd"})
    assert r.status_code == 404

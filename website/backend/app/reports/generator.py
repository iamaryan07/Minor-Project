"""Report Generator: builds downloadable PDF and CSV reports.

The PDF is assembled with ReportLab (Platypus) and embeds chart images rendered
with a headless Matplotlib ``Agg`` backend from the *same* chart specs the
frontend renders interactively with Plotly.

The generator is question-aware: it only includes sections relevant to the
question category, numbers those sections continuously (no gaps), and never
emits an empty heading. Charts are validated before rendering — invalid or
empty charts are omitted and recorded as warnings.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.agents.visualization import is_valid_chart  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

MAX_CHART_IMAGES = 6


def generate_report(
    settings: Settings,
    dataset_id: str,
    objective: str,
    profile: Dict[str, Any],
    findings: Dict[str, Any],
    question_category: str = "full_analysis",
) -> Dict[str, Any]:
    directory = settings.reports_path / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    image_dir = directory / "images"
    image_dir.mkdir(exist_ok=True)

    chart_images, chart_warnings = _render_chart_images(findings.get("charts", []), image_dir)
    sections = plan_sections(findings, question_category)
    pdf_path = _build_pdf(directory, dataset_id, objective, profile, findings, chart_images, sections)
    csv_paths = _build_csvs(directory, findings)

    files = [
        {"name": "report.pdf", "path": str(pdf_path.relative_to(settings.reports_path)), "size": pdf_path.stat().st_size},
    ]
    for name, path in csv_paths:
        files.append(
            {"name": name, "path": str(path.relative_to(settings.reports_path)), "size": path.stat().st_size}
        )

    return {
        "generated": True,
        "directory": str(directory.relative_to(settings.reports_path)),
        "files": files,
        "sections": [s["title"] for s in sections],
        "chart_warnings": chart_warnings,
        "generated_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Section planning (pure — unit tested for numbering and empty-heading logic)
# ---------------------------------------------------------------------------

def plan_sections(findings: Dict[str, Any], question_category: str) -> List[Dict[str, Any]]:
    """Return the ordered, continuously-numbered list of report sections.

    A section is only included when it is relevant to the question category
    *and* it has content, so the report never has an empty or out-of-scope
    heading. The numbering is assigned here (1, 2, 3, ...).
    """
    cleaning = findings.get("cleaning") or {}
    eda = findings.get("eda") or {}
    charts = findings.get("charts") or []
    anomaly = findings.get("anomaly") or {}
    forecast = findings.get("forecast") or {}
    limitations = findings.get("limitations") or []

    # Which section kinds are relevant to this question category.
    relevant = {
        "cleaning": question_category == "full_analysis",
        "insights": question_category == "full_analysis",
        "correlations": question_category == "full_analysis",
        "charts": question_category in ("full_analysis", "visualization"),
        "anomaly": question_category in ("full_analysis", "anomalies"),
        "forecast": question_category in ("full_analysis", "forecasting"),
        "limitations": True,
    }

    sections: List[Dict[str, Any]] = []

    if relevant["cleaning"] and cleaning:
        sections.append({"title": "Data Cleaning", "kind": "cleaning", "data": cleaning})

    insights = eda.get("insights") or []
    if relevant["insights"] and insights:
        sections.append({"title": "Key Insights", "kind": "insights", "data": {"insights": insights}})

    correlations = eda.get("correlations") or []
    if relevant["correlations"] and correlations:
        sections.append({"title": "Correlations", "kind": "correlations", "data": {"correlations": correlations}})

    if relevant["charts"] and charts:
        sections.append({"title": "Visualizations", "kind": "charts", "data": {"charts": charts}})

    if relevant["anomaly"] and anomaly and (anomaly.get("anomalies") or anomaly.get("method_description")):
        sections.append({"title": "Anomaly Detection", "kind": "anomaly", "data": anomaly})

    if relevant["forecast"] and forecast and forecast.get("applicable"):
        sections.append({"title": "Forecast", "kind": "forecast", "data": forecast})

    if relevant["limitations"] and limitations:
        sections.append({"title": "Limitations", "kind": "limitations", "data": {"limitations": limitations}})

    for index, section in enumerate(sections, start=1):
        section["number"] = index
    return sections


# ---------------------------------------------------------------------------
# Chart → matplotlib image
# ---------------------------------------------------------------------------

def _render_chart_images(
    charts: List[Dict[str, Any]],
    image_dir: Path,
) -> Tuple[List[Tuple[Dict[str, Any], str]], List[str]]:
    """Render valid charts to PNG. Returns ([(chart, path), ...], warnings).

    Charts that fail validation are omitted and reported as warnings.
    """
    images: List[Tuple[Dict[str, Any], str]] = []
    warnings: List[str] = []
    rendered = 0
    for chart in charts:
        if rendered >= MAX_CHART_IMAGES:
            warnings.append(f"Chart '{chart.get('id')}' omitted: image limit reached.")
            continue
        if not is_valid_chart(chart):
            warnings.append(
                f"Chart '{chart.get('id')}' ({chart.get('type')}) omitted: no usable data."
            )
            continue
        try:
            path = _render_one(chart, image_dir)
            if path:
                images.append((chart, str(path)))
                rendered += 1
            else:
                warnings.append(f"Chart '{chart.get('id')}' omitted: unsupported type.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not render chart '%s': %s", chart.get("id"), exc)
            warnings.append(f"Chart '{chart.get('id')}' omitted: rendering failed.")
    return images, warnings


def _render_one(chart: Dict[str, Any], image_dir: Path) -> Optional[str]:
    chart_type = chart.get("type")
    data = chart.get("data") or {}
    title = chart.get("title", "Chart")
    x_label = chart.get("x_label", "")
    y_label = chart.get("y_label", "")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    fig.patch.set_facecolor("white")

    if chart_type == "heatmap":
        columns = data.get("columns", [])
        values = data.get("values", [])
        if columns and values:
            im = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(columns)))
            ax.set_xticklabels(columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(columns)))
            ax.set_yticklabels(columns, fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.046)
        else:
            plt.close(fig)
            return None
    elif chart_type == "histogram":
        x = [float(v) for v in (data.get("x") or [])]
        y = [float(v) for v in (data.get("y") or [])]
        edges = data.get("edges") or []
        # Use the real bin width so bars fill the bins (prevents invisible
        # thin bars for wide-range data such as spend).
        if len(edges) >= 2:
            width = edges[1] - edges[0]
        elif len(x) >= 2:
            width = x[1] - x[0]
        else:
            width = 0.8
        if width <= 0:
            width = 0.8
        ax.bar(x, y, width=width, color="#4f86f7", edgecolor="white", align="center")
    elif chart_type == "bar":
        x = data.get("x", [])
        y = data.get("y", [])
        ax.bar([str(v)[:16] for v in x], y, color="#4f86f7")
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    elif chart_type == "scatter":
        ax.scatter(data.get("x", []), data.get("y", []), s=8, alpha=0.6, color="#4f86f7")
    elif chart_type == "line":
        ax.plot(data.get("x", []), data.get("y", []), color="#4f86f7", linewidth=1.4)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    else:
        plt.close(fig)
        return None

    ax.set_title(title, fontsize=10)
    if x_label:
        ax.set_xlabel(x_label, fontsize=8)
    if y_label:
        ax.set_ylabel(y_label, fontsize=8)
    fig.tight_layout()

    path = image_dir / f"{chart.get('id', 'chart')}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _build_pdf(
    directory: Path,
    dataset_id: str,
    objective: str,
    profile: Dict[str, Any],
    findings: Dict[str, Any],
    chart_images: List[Tuple[Dict[str, Any], str]],
    sections: List[Dict[str, Any]],
) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    pdf_path = directory / "report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4, rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="Autonomous Data Analyst Report",
    )
    styles = getSampleStyleSheet()
    story: List[Any] = []

    def heading(text: str):
        story.append(Paragraph(text, styles["Heading1"]))
        story.append(Spacer(1, 6))

    def para(text: str):
        story.append(Paragraph(str(text), styles["BodyText"]))
        story.append(Spacer(1, 4))

    # Title block (not a numbered section).
    story.append(Paragraph("Autonomous Data Analyst Report", styles["Title"]))
    story.append(Spacer(1, 6))
    para(f"Dataset ID: {dataset_id}")
    para(f"Question / objective: {objective or 'General-purpose analysis'}")
    para(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    para(
        f"Shape: {profile.get('rows')} rows x {profile.get('columns')} columns · "
        f"{profile.get('total_missing')} missing values · {profile.get('duplicate_rows')} duplicates"
    )
    story.append(Spacer(1, 10))

    # Numbered sections.
    for section in sections:
        heading(f"{section['number']}. {section['title']}")
        _render_section_body(section, chart_images, para, story)

    doc.build(story)
    return pdf_path


def _render_section_body(section: Dict[str, Any], chart_images, para, story) -> None:
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Spacer

    kind = section["kind"]
    data = section["data"]

    if kind == "cleaning":
        ops = data.get("operations") or []
        if ops:
            rows = [["Operation", "Column", "Affected"]]
            for op in ops:
                rows.append([op.get("description", ""), op.get("column") or "—", str(op.get("count", op.get("rows_removed", "—")))])
            story.append(_styled_table(rows))
        else:
            para("No cleaning operations were required.")
        para(
            f"Original shape: {data.get('original_shape')} → Cleaned shape: "
            f"{data.get('cleaned_shape')}. The original dataset was preserved; "
            "cleaning was applied to a working copy."
        )

    elif kind == "insights":
        for insight in data.get("insights", []):
            para(f"• {insight}")

    elif kind == "correlations":
        rows = [["Feature A", "Feature B", "r", "Strength"]]
        for c in data.get("correlations", [])[:10]:
            rows.append([c["x"], c["y"], str(c["correlation"]), c["strength"]])
        story.append(_styled_table(rows))

    elif kind == "charts":
        for chart, image in chart_images:
            try:
                story.append(Image(image, width=16 * cm, height=7.9 * cm))
                story.append(Spacer(1, 2))
                para(chart.get("description", ""))
                story.append(Spacer(1, 8))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not embed image: %s", exc)

    elif kind == "anomaly":
        para(str(data.get("method_description", "")) or "Anomaly detection was performed.")
        anomaly_rows = data.get("anomalies") or []
        if anomaly_rows:
            rows = [["Column", "Row", "Value", "Reason"]]
            for a in anomaly_rows[:15]:
                rows.append([a["column"], str(a["index"]), str(a["value"]), a.get("reason", "")[:60]])
            story.append(_styled_table(rows))
        summary = data.get("summary") or {}
        para(f"Total anomalies detected: {summary.get('total_anomalies', 0)}")

    elif kind == "forecast":
        para(
            f"Method: {data.get('method')} over {data.get('horizon')} future periods "
            f"for '{data.get('target_column')}'."
        )
        rows = [["Period", "Forecast"]]
        for point in data.get("forecast", [])[:12]:
            rows.append([str(point.get("t")), str(point.get("y"))])
        story.append(_styled_table(rows))
        for lim in data.get("limitations", [])[:6]:
            para(f"• {lim}")

    elif kind == "limitations":
        for lim in data.get("limitations", []):
            para(f"• {lim}")


def _styled_table(rows: List[List[Any]]) -> Table:
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle

    table = Table(rows)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f86f7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fc")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


# ---------------------------------------------------------------------------
# CSVs
# ---------------------------------------------------------------------------

def _build_csvs(directory: Path, findings: Dict[str, Any]) -> List[tuple[str, Path]]:
    outputs: List[tuple[str, Path]] = []

    summary_path = directory / "summary.csv"
    profile = findings.get("profile", {})
    cleaning = findings.get("cleaning") or {}
    anomaly = findings.get("anomaly") or {}
    forecast = findings.get("forecast") or {}

    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerow(["rows", profile.get("rows")])
        writer.writerow(["columns", profile.get("columns")])
        writer.writerow(["missing_values", profile.get("total_missing")])
        writer.writerow(["duplicate_rows", profile.get("duplicate_rows")])
        if cleaning:
            writer.writerow(["cleaning_operations", len(cleaning.get("operations", []))])
        if anomaly:
            writer.writerow(["anomalies", (anomaly.get("summary") or {}).get("total_anomalies")])
        if forecast and forecast.get("applicable"):
            writer.writerow(["forecast_applied", True])
        for insight in (findings.get("eda") or {}).get("insights", []):
            writer.writerow(["insight", insight])
    outputs.append(("summary.csv", summary_path))

    anomaly_rows = anomaly.get("anomalies") or []
    if anomaly_rows:
        anomaly_path = directory / "anomalies.csv"
        with open(anomaly_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["column", "index", "value", "reason"])
            for a in anomaly_rows:
                writer.writerow([a["column"], a["index"], a["value"], a.get("reason", "")])
        outputs.append(("anomalies.csv", anomaly_path))

    if forecast.get("applicable"):
        forecast_path = directory / "forecast.csv"
        with open(forecast_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["period", "forecast"])
            for point in forecast.get("forecast", []):
                writer.writerow([point.get("t"), point.get("y")])
        outputs.append(("forecast.csv", forecast_path))

    return outputs

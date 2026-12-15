"""Dataset loading and validation for CSV and Excel files.

The loader is deliberately forgiving (it tries several encodings and
delimiters for CSV) but strict about the *type* of file it will accept, and it
records exactly what it did so the rest of the pipeline can report it.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from app.core.exceptions import EmptyDatasetError, FileTypeError

# Accepted extensions (lower-cased).
CSV_EXTENSIONS = {".csv", ".tsv", ".txt"}
EXCEL_EXTENSIONS = {".xlsx", ".xls", ".xlsm"}
SUPPORTED_EXTENSIONS = CSV_EXTENSIONS | EXCEL_EXTENSIONS

_CSV_ENCODINGS = ("utf-8-sig", "utf-8", "latin-1", "cp1252")


def _read_csv_robust(path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read a CSV/TSV file, trying common encodings and delimiter sniffing."""
    last_error: Exception | None = None
    for encoding in _CSV_ENCODINGS:
        try:
            # Sniff the delimiter on the first chunk so both "," and ";" work.
            with open(path, "r", encoding=encoding) as handle:
                sample = handle.read(4096)
            df = pd.read_csv(
                path,
                sep=None,
                engine="python",
                encoding=encoding,
                encoding_errors="replace",
                on_bad_lines="skip",
            )
            info = {
                "engine": "pandas",
                "format": "csv",
                "encoding": encoding,
                "delimiter": _sniff_delimiter(sample),
            }
            return df, info
        except Exception as exc:  # noqa: BLE001 - we try several encodings
            last_error = exc

    raise FileTypeError(
        "Could not parse the CSV file with any supported encoding.",
        cause=str(last_error),
    )


def _sniff_delimiter(sample: str) -> str | None:
    import csv

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter or ","
    except Exception:  # noqa: BLE001
        return ","


def _read_excel(path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    try:
        df = pd.read_excel(path)
    except Exception as exc:  # noqa: BLE001
        raise FileTypeError(
            "Could not parse the Excel file.", cause=str(exc)
        ) from exc
    return df, {"engine": "openpyxl", "format": "excel"}


def load_dataframe(path: Path, filename: str | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a supported file into a DataFrame.

    Returns ``(dataframe, load_info)``. Raises :class:`FileTypeError` for
    unsupported files and :class:`EmptyDatasetError` when nothing was loaded.
    """
    name = (filename or path.name).lower()
    suffix = Path(name).suffix

    if suffix in CSV_EXTENSIONS:
        df, info = _read_csv_robust(path)
    elif suffix in EXCEL_EXTENSIONS:
        df, info = _read_excel(path)
    else:
        raise FileTypeError(
            f"Unsupported file type '{suffix or '(none)'}'. "
            "Supported types: .csv, .tsv, .txt, .xlsx, .xls, .xlsm."
        )

    # Clean up unnamed / empty columns and rows.
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")
    df = df.loc[:, ~df.columns.duplicated()].copy()

    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError(
            "The dataset contains no usable rows or columns after loading."
        )

    info["rows"] = int(df.shape[0])
    info["columns"] = int(df.shape[1])
    return df, info


def validate_upload(
    content: bytes,
    filename: str,
    max_size_mb: int,
) -> Path:
    """Validate raw upload bytes and persist them to a temporary path.

    Returns the path where the uploaded file was written. The caller is
    responsible for moving it into dataset storage and for cleanup.
    """
    from app.core.exceptions import FileTooLargeError

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise FileTypeError(
            f"Unsupported file type '{suffix or '(none)'}'.",
        )

    if len(content) > max_size_mb * 1024 * 1024:
        raise FileTooLargeError(
            f"The uploaded file exceeds the {max_size_mb} MB limit."
        )

    if len(content) == 0:
        raise EmptyDatasetError("The uploaded file is empty.")

    # We write to a temporary file under the OS temp directory first; the
    # dataset store moves it into the managed data directory afterwards.
    import tempfile

    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(content)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def read_uploaded_bytes(content: bytes, filename: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a DataFrame straight from in-memory upload bytes."""
    suffix = Path(filename).suffix.lower()
    buffer = io.BytesIO(content)
    if suffix in CSV_EXTENSIONS:
        for encoding in _CSV_ENCODINGS:
            try:
                df = pd.read_csv(
                    buffer,
                    sep=None,
                    engine="python",
                    encoding=encoding,
                    encoding_errors="replace",
                    on_bad_lines="skip",
                )
                return df, {"engine": "pandas", "format": "csv", "encoding": encoding}
            except Exception:  # noqa: BLE001
                buffer.seek(0)
        raise FileTypeError("Could not parse the CSV file.")
    if suffix in EXCEL_EXTENSIONS:
        try:
            df = pd.read_excel(buffer)
            return df, {"engine": "openpyxl", "format": "excel"}
        except Exception as exc:  # noqa: BLE001
            raise FileTypeError("Could not parse the Excel file.") from exc
    raise FileTypeError(f"Unsupported file type '{suffix or '(none)'}'.")

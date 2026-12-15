"""Tests for the dataset loader: CSV, Excel, invalid types and malformed data."""

from __future__ import annotations

import pandas as pd
import pytest

from app.core.exceptions import EmptyDatasetError, FileTypeError
from app.services.loader import load_dataframe, read_uploaded_bytes, validate_upload


def _write_csv(tmp_path, content: str, name="data.csv"):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_load_csv_basic(tmp_path):
    path = _write_csv(tmp_path, "a,b,c\n1,2,3\n4,5,6\n")
    df, info = load_dataframe(path)
    assert list(df.columns) == ["a", "b", "c"]
    assert len(df) == 2
    assert info["format"] == "csv"


def test_load_csv_semicolon_delimiter(tmp_path):
    path = _write_csv(tmp_path, "x;y;z\n1;2;3\n4;5;6\n")
    df, info = load_dataframe(path)
    assert list(df.columns) == ["x", "y", "z"]
    assert len(df) == 2


def test_load_tsv(tmp_path):
    path = _write_csv(tmp_path, "x\ty\n1\t2\n3\t4\n", name="data.tsv")
    df, _ = load_dataframe(path)
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 2


def test_load_excel(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(path, index=False)
    df, info = load_dataframe(path)
    assert list(df.columns) == ["a", "b"]
    assert info["format"] == "excel"


def test_unsupported_file_type(tmp_path):
    path = tmp_path / "data.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(FileTypeError):
        load_dataframe(path)


def test_validate_upload_rejects_unsupported(tmp_path):
    with pytest.raises(FileTypeError):
        validate_upload(b"hello", "file.exe", max_size_mb=10)


def test_validate_upload_rejects_too_large(tmp_path):
    with pytest.raises(Exception):  # FileTooLargeError
        validate_upload(b"x" * (2 * 1024 * 1024), "big.csv", max_size_mb=1)


def test_load_empty_csv(tmp_path):
    path = _write_csv(tmp_path, "a,b,c\n")
    with pytest.raises(EmptyDatasetError):
        load_dataframe(path)


def test_load_malformed_csv_is_forgiving(tmp_path):
    # Rows with extra/missing columns should not crash the loader.
    path = _write_csv(tmp_path, "a,b\n1,2\n3\n4,5,6\n")
    df, _ = load_dataframe(path)
    assert len(df) >= 1


def test_read_uploaded_bytes_csv():
    content = b"a,b\n1,2\n3,4\n"
    df, info = read_uploaded_bytes(content, "d.csv")
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_read_uploaded_bytes_rejects_bad_type():
    from app.core.exceptions import FileTypeError

    with pytest.raises(FileTypeError):
        read_uploaded_bytes(b"x", "d.xyz")

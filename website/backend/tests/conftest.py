"""Pytest fixtures and test-session configuration.

At import time we redirect all data storage to a temporary directory, force the
deterministic TF-IDF embedding fallback (no model download), and disable the
LLM so the test suite runs fully offline and deterministically.
"""

from __future__ import annotations

import os
import shutil
import tempfile

# --- Session-wide environment (must run before any app import) ------------
_TEST_DATA_DIR = tempfile.mkdtemp(prefix="ada_test_data_")
os.environ["DATA_DIR"] = _TEST_DATA_DIR
os.environ["EMBEDDING_MODE"] = "tfidf"
os.environ["GROQ_API_KEY"] = ""
os.environ["MAX_HEALING_ATTEMPTS"] = "3"

from app.core.config import reset_settings_cache  # noqa: E402

reset_settings_cache()

import pytest  # noqa: E402


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def settings():
    from app.core.config import get_settings

    return get_settings()


@pytest.fixture
def sample_df():
    import numpy as np
    import pandas as pd

    return pd.DataFrame(
        {
            "age": [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 120, 28],
            "salary": [30000, 32000, 34000, 36000, 38000, 40000, 42000, 44000, 46000, 48000, 50000, 31000],
            "department": ["HR", "IT", "IT", "Sales", "HR", "IT", "Sales", "HR", "IT", "Sales", "HR", "IT"],
            "city": ["NY", "SF", "NY", "LA", "NY", "SF", "LA", "NY", "SF", "LA", "NY", "SF"],
        }
    )


@pytest.fixture
def dirty_df():
    import pandas as pd

    return pd.DataFrame(
        {
            "value": ["10", "20", "30", "abc", "40", "10", None],
            "label": ["a", "b", "a", "b", "a", "b", "a"],
            "date": ["2024-01-01", "2024-01-02", "bad-date", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07"],
        }
    )


@pytest.fixture
def timeseries_df():
    import pandas as pd

    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    import numpy as np

    values = 100 + np.arange(30) * 2 + np.sin(np.arange(30)) * 5
    return pd.DataFrame({"date": dates, "sales": values})

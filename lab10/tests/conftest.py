import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import DEFAULT_CARD, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent
FIXED = ROOT / "tests" / "data" / "fixed_test_1000.npz"


def pytest_sessionstart(session):
    missing = [p for p in (DEFAULT_MODEL, DEFAULT_CARD, FIXED, ROOT / "model" / "reference_stats.npz") if not p.exists()]
    if missing:
        raise pytest.UsageError("missing artifact(s): " + ", ".join(str(m.relative_to(ROOT)) for m in missing)
                                + "\nRun: python scripts/setup_artifacts.py (once) and commit the generated files.")


@pytest.fixture(scope="session")
def card():
    return json.loads(DEFAULT_CARD.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def fixed_set():
    z = np.load(FIXED)
    return z["images"], z["labels"]


@pytest.fixture()
def client(tmp_path):
    """A fresh app per test (own log directory); the context manager runs the startup that loads the model."""
    with TestClient(create_app(log_dir=tmp_path / "logs")) as c:
        c.log_path = tmp_path / "logs" / "requests.jsonl"
        yield c


@pytest.fixture()
def good_image(fixed_set):
    from app.preprocessing import normalize_uint8
    return normalize_uint8(fixed_set[0][0]).tolist()

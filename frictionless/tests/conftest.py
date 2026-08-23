import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ["PIPELINE_FAST"] = "1"
# Keep the unit/integration suite offline + deterministic even when torch /
# transformers are installed: force DEMO inference (real models are exercised by
# scripts/real_vision_smoke.py, not by pytest).
os.environ["AI_MODE"] = "demo"
os.environ["HF_HUB_OFFLINE"] = "1"
# The suite predates login and exercises role scoping through the legacy
# query-param identity. In the shipped app this fallback is OFF by default
# (unauthenticated requests get 401); token-based access is covered by
# dedicated tests in test_security.py.
os.environ["AUTH_ALLOW_QUERY_ROLES"] = "1"
# No SMTP in the suite. frictionless/.env carries working Mailtrap credentials
# and config._load_dotenv picks them up, which would have the tests posting to a
# real inbox - and waiting on the network to do it.
os.environ["SMTP_HOST"] = ""
# The deadline sweep is a background ticker; tests drive intake.advance directly.
os.environ["DEADLINE_SWEEP_SECONDS"] = "0"
# frictionless/.env carries a live Gemini key and two-minute demo windows, and
# config._load_dotenv picks both up. Neither belongs in the suite: the first
# would put a network call in every document test, the second would have the
# tests asserting demo timings instead of the shipped policy. Both regimes get
# their own explicit tests (test_evidence_gate.py) that opt in by setting these.
os.environ["GEMINI_API_KEY"] = ""
os.environ["DEMO_DEADLINES"] = "0"

from app import config, db  # noqa: E402


@pytest.fixture(scope="session")
def db_path():
    """A fully-built database (curated + small synthetic set) in a temp file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    config.DB_PATH = Path(path)
    db.init_db(path)
    conn = db.connect(path)
    from build_db import load_reference_data, load_curated, load_demo_extensions
    load_reference_data(conn)
    load_curated(conn)
    load_demo_extensions(conn)
    conn.close()
    # Mirror build_db: card members need charges they have not already disputed,
    # or nothing can exercise self-service filing.
    from seed_purchases import seed
    seed(Path(path))
    conn = db.connect(path)
    from generate_synthetic import generate
    generate(conn, 300)
    conn.close()
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture()
def conn(db_path):
    c = db.connect(db_path)
    yield c
    c.close()


@pytest.fixture(scope="module")
def client(db_path):
    """An authenticated-API TestClient over the fully built demo database."""
    from fastapi.testclient import TestClient
    from app.main import app
    config.DB_PATH = Path(db_path)
    with TestClient(app) as c:
        yield c

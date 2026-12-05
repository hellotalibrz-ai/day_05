import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA, settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Run every test against a temp copy of the data dir, mock LLM, and fast timing."""
    for f in ("runbook.yaml", "past_incidents.yaml", "thresholds.yaml"):
        shutil.copy(DATA / f, tmp_path / f)
    monkeypatch.setattr(settings, "runbook_path", tmp_path / "runbook.yaml")
    monkeypatch.setattr(settings, "kb_path", tmp_path / "past_incidents.yaml")
    monkeypatch.setattr(settings, "thresholds_path", tmp_path / "thresholds.yaml")
    monkeypatch.setattr(settings, "db_path", tmp_path / "events.db")
    monkeypatch.setattr(settings, "mock_llm", True)
    monkeypatch.setattr(settings, "tick_seconds", 0.01)
    monkeypatch.setattr(settings, "step_delay", 0.0)
    from app.llm import llm
    llm.calls.clear()

"""Configuration: .env + thresholds.yaml. The API key is read only from the environment / .env."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
load_dotenv(ROOT / ".env")


def _key() -> str:
    # accept the documented name and the legacy OPEN_ROUTER_KEY spelling
    for name in ("OPENROUTER_API_KEY", "OPEN_ROUTER_KEY"):
        v = os.getenv(name, "").strip()
        if v:
            return v
    return ""


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class Settings:
    api_key = _key()
    model = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5-5").strip()
    mock_llm = os.getenv("MOCK_LLM", "false").lower() in ("1", "true", "yes")
    tick_seconds = _f("TICK_SECONDS", 1.0)
    step_delay = _f("STEP_DELAY", 0.8)
    auto_run_seconds = _f("AUTO_RUN_SECONDS", 0)
    price_in = _f("PRICE_IN_PER_M", 3.0)
    price_out = _f("PRICE_OUT_PER_M", 15.0)
    db_path = DATA / "events.db"
    runbook_path = DATA / "runbook.yaml"
    kb_path = DATA / "past_incidents.yaml"
    thresholds_path = DATA / "thresholds.yaml"


settings = Settings()


def load_thresholds() -> dict:
    return yaml.safe_load(settings.thresholds_path.read_text())


def validate_startup() -> None:
    if not settings.mock_llm and not settings.api_key:
        raise SystemExit(
            "OPENROUTER_API_KEY is missing. Add it to .env (see .env.example) "
            "or set MOCK_LLM=true to run offline."
        )

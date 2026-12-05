# AIOps Agents: Observability → SRE → RCA → Human, with a RAG chatbot

Prototype incident-response system. All telemetry, logs, deploys and faults are **synthetic**; all remediation is **simulated**. Nothing touches real systems.

## Run
```bash
uv sync                   # creates .venv and installs from pyproject.toml / uv.lock
cp .env.example .env      # put your key in OPENROUTER_API_KEY (legacy name OPEN_ROUTER_KEY also accepted)
uv run python -m app             # http://127.0.0.1:8000
MOCK_LLM=true uv run python -m app   # fully offline, no API calls
uv run pytest -q            # 11 tests, LLM mocked
```
The app refuses to start without a key unless `MOCK_LLM=true`. Model defaults to `anthropic/claude-sonnet-5-5` (`OPENROUTER_MODEL`).

## Flow
```
synthetic metrics ─► Observability ──handoff──► SRE ──handoff──► RCA ──handoff──► Human
  (6 metrics,        threshold breach     runbook RAG match     timeline +        approve / edit / reject
   5 faults +        sustained N ticks    → simulated fix       ranked hypotheses  + add runbook entry
   1 benign blip)                         → verify recovery     + LLM judge             │
                                          else debug tools                              ▼
                                          else escalate        runbook re-indexed → next time SRE auto-fixes
```
- **Handoffs** are Pydantic-validated JSON (`app/models.py`), stored in SQLite (`data/events.db`, reset each start) and shown live.
- **Scenarios:** memory leak, bad deploy, DB pool exhaustion (runbook fixes exist → SRE resolves); downstream outage and a novel conntrack fault (no fix → RCA → human). The benign blip must *not* raise an incident.
- **Ground truth** (hidden from agents) drives the quality KPIs and decides whether a simulated fix really cures a fault.

## Tabs
Live Dashboard (Grafana-style panels, threshold lines, table view) · Agent Live View (pipeline + per-agent lanes: steps, tool calls, RAG hits, LLM calls, handoffs) · KPI Evaluation (system / process / quality per agent, target + pass/fail + sparkline) · Chatbot (RAG with citations) · Runbook & HITL.

## Demo script
1. Dashboard → **DB connection pool exhaustion**: SRE matches RB-003 and auto-resolves.
2. **Novel: conntrack exhaustion**: no runbook match → debug fails → RCA → appears in *Runbook & HITL*.
3. Approve with "add runbook entry" ticked (action `raise_conntrack_limit`).
4. Re-inject conntrack: SRE now resolves it itself. Check KPI tab.

## Notes / deviations
- RAG uses a local **BM25** index (pure Python) rather than a vector DB, so there is no embedding download and it works offline. The OpenRouter model is used for chat/agent reasoning only.
- In `MOCK_LLM` mode, agents use deterministic heuristics (also the fallback if an API call fails, shown as an ERROR event), so mock KPIs look near-perfect; use the live model for meaningful quality numbers.
- Cost KPI uses `PRICE_IN_PER_M` / `PRICE_OUT_PER_M`, which are assumed prices, so adjust them.
- Tunables: `data/thresholds.yaml`, `TICK_SECONDS`, `STEP_DELAY`, `AUTO_RUN_SECONDS`.

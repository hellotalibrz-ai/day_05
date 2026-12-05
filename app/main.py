import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import kpi as kpi_mod
from .config import settings, validate_startup
from .llm import LLMError, llm
from .orchestrator import Engine
from .synthetic.scenarios import ACTION_DESC, ACTIONS, CAUSE_TITLES, SCENARIOS

STATIC = Path(__file__).parent / "static"
engine: Engine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    validate_startup()
    engine = Engine()
    engine.bus.publish("system", "status", f"System started (model={settings.model}, mock={settings.mock_llm})")
    task = asyncio.create_task(engine.run())
    yield
    engine.running = False
    task.cancel()


app = FastAPI(title="AIOps Agents", lifespan=lifespan)


class Trigger(BaseModel):
    scenario: str


class Review(BaseModel):
    decision: str
    notes: str = ""
    root_cause_key: str | None = None
    action: str | None = None


class RunbookIn(BaseModel):
    title: str
    symptoms: str
    fix: str
    action: str | None = None
    diagnosis: str = ""
    owner: str = "sre-oncall"


class ChatIn(BaseModel):
    message: str


class AutoIn(BaseModel):
    seconds: float


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def _incident_view(i):
    d = i.model_dump()
    d["rca"] = {k: v for k, v in d["rca"].items() if k != "context"}
    d["sre"] = {k: v for k, v in d["sre"].items() if not k.startswith("_eval")}
    # ground truth is exposed to the UI only for evaluation display
    return d


@app.get("/api/state")
def state():
    e = engine
    return {
        "config": {"model": settings.model, "mock": settings.mock_llm, "key_present": bool(settings.api_key),
                   "auto_run_seconds": settings.auto_run_seconds, "tick_seconds": settings.tick_seconds},
        "thresholds": e.th, "metrics": list(e.sim.history)[-150:],
        "incidents": [_incident_view(i) for i in e.incidents.values()],
        "events": [ev.model_dump() for ev in list(e.bus.recent)[-250:]],
        "runbook": e.rag.runbook,
        "scenarios": [{"id": s.id, "name": s.name, "benign": s.benign} for s in SCENARIOS.values()],
        "actions": [{"id": a, "desc": ACTION_DESC[a]} for a in ACTIONS],
        "causes": CAUSE_TITLES, "fault_active": e.sim.active.id if e.sim.active else None,
    }


@app.get("/api/stream")
async def stream():
    q = engine.bus.subscribe()

    async def gen():
        try:
            while True:
                try:
                    kind, payload = await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if kind == "incident":
                    payload = _incident_view_dict(payload)
                yield f"event: {kind}\ndata: {json.dumps(payload, default=str)}\n\n"
        finally:
            engine.bus.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _incident_view_dict(d: dict) -> dict:
    d["rca"] = {k: v for k, v in d["rca"].items() if k != "context"}
    d["sre"] = {k: v for k, v in d["sre"].items() if not k.startswith("_eval")}
    return d


@app.post("/api/trigger")
def trigger(t: Trigger):
    ok, msg = engine.trigger(t.scenario)
    if not ok:
        raise HTTPException(409, msg)
    return {"ok": True, "scenario": msg}


@app.post("/api/auto")
def auto(a: AutoIn):
    settings.auto_run_seconds = max(0.0, a.seconds)
    engine.auto_next = 0
    return {"auto_run_seconds": settings.auto_run_seconds}


@app.post("/api/incidents/{incident_id}/review")
def review(incident_id: str, r: Review):
    try:
        return engine.review(incident_id, r.decision, r.notes, r.root_cause_key, r.action)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/runbook")
def runbook():
    return engine.rag.runbook


@app.post("/api/runbook")
def add_runbook(r: RunbookIn):
    if r.action and r.action not in ACTIONS:
        raise HTTPException(400, f"action must be one of {list(ACTIONS)}")
    entry = engine.rag.add_runbook_entry(r.title, r.symptoms, r.fix, r.action, r.diagnosis, r.owner)
    engine.bus.publish("human", "status", f"Runbook entry {entry['id']} added and re-indexed: {entry['title']}", entry=entry)
    return entry


@app.get("/api/kpi")
def kpis():
    return kpi_mod.compute(engine)


@app.post("/api/chat")
async def chat(c: ChatIn):
    e = engine
    hits = e.rag.search(c.message, k=4)
    live = [f"{i.id} [{i.status}]: " + "; ".join(h.summary for h in i.handoffs[-1:]) for i in list(e.incidents.values())[-3:]]
    ctx = "\n".join(f"[{h['id']}] ({h['kind']}) {h['title']}\n  symptoms: {h['doc'].get('symptoms','')}\n  "
                    f"{'fix: ' + h['doc']['fix'] if h['kind']=='runbook' else 'root cause: ' + h['doc'].get('root_cause','') + ' | resolution: ' + h['doc'].get('resolution','')}"
                    for h in hits)
    if hits:
        h = hits[0]
        mock = (f"Based on [{h['id']}] {h['title']}: " +
                (h['doc']['fix'] if h['kind'] == 'runbook' else h['doc'].get('resolution', '')) +
                (f" Also see [{hits[1]['id']}]." if len(hits) > 1 else ""))
    else:
        mock = "I could not find anything relevant in the runbook or past incidents."
    system = ("You are an SRE knowledge assistant. Answer ONLY from the provided runbook/incident context and live "
              "incident status. Cite sources like [RB-001]. If the context does not cover it, say so.")
    user = f"Context:\n{ctx or '(none)'}\n\nLive incidents:\n{chr(10).join(live) or '(none)'}\n\nQuestion: {c.message}"
    try:
        answer = await asyncio.to_thread(llm.chat, "chatbot", "chat", system, user, mock_text=mock)
    except LLMError as ex:
        answer = f"LLM unavailable ({str(ex)[:120]}). Closest knowledge: " + mock
    return {"answer": answer, "sources": [{"id": h["id"], "kind": h["kind"], "title": h["title"], "score": h["score"]} for h in hits]}

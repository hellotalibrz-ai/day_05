import json
import re

from ..models import Hypothesis, Incident, now
from ..synthetic.scenarios import ACTIONS, CAUSE_TITLES
from .base import BaseAgent
from .heuristics import action_for, diagnose, related_causes

FIX_TEXT = {
    "memory_leak": "Restart pods now; profile heap and fix the retained SessionStore cache.",
    "bad_deploy": "Roll back to v2.13.9; fix PromoService null handling before redeploy.",
    "db_pool_exhaustion": "Raise pool size, kill idle-in-transaction sessions, fix leaking transaction code path.",
    "dependency_outage": "Enable circuit breaker + fallback for payments-gateway; wait for provider recovery.",
    "conntrack_exhaustion": "Raise nf_conntrack_max, flush stale entries, tune connection reuse/timeouts.",
    "unknown": "Gather more telemetry (packet captures, node-level metrics) before acting.",
}
PREVENT = {
    "memory_leak": ["Add heap-growth alert", "Add soak test to CI"],
    "bad_deploy": ["Canary releases with auto-rollback", "Error-budget gate on deploys"],
    "db_pool_exhaustion": ["Alert on idle-in-transaction count", "Set statement/idle timeouts"],
    "dependency_outage": ["Circuit breakers on all external clients", "Secondary provider"],
    "conntrack_exhaustion": ["Alert on nf_conntrack_count/max > 80%", "Capacity-plan node networking"],
    "unknown": ["Improve node-level observability"],
}


def _norm(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_.]+", s.lower()))


def grounded_ratio(evidence: list[str], context: str) -> float:
    """Share of evidence items traceable to the context supplied to the agent (hallucination guard)."""
    if not evidence:
        return 0.0
    lines = [l for l in context.splitlines() if l.strip()]
    ok = 0
    for e in evidence:
        en = _norm(e)
        if not en:
            continue
        if e.lower().strip() in context.lower() or any(len(en & _norm(l)) / len(en) >= 0.7 for l in lines):
            ok += 1
    return ok / len(evidence)


class RCAAgent(BaseAgent):
    name = "rca"

    def __init__(self, bus, sim, rag):
        super().__init__(bus, sim)
        self.rag = rag

    def _metric_summary(self, inc: Incident) -> list[str]:
        hist = list(self.sim.history)[-60:]
        out = []
        for k in ("cpu_pct", "memory_pct", "latency_p95_ms", "error_rate_pct", "queue_depth", "db_pool_util_pct"):
            vals = [h[k] for h in hist]
            out.append(f"metric {k}: min={min(vals):.1f} peak={max(vals):.1f} last={vals[-1]:.1f}")
        return out

    async def run(self, inc: Incident, incoming):
        inc.rca_started_at = now()
        self.emit("step", f"Received handoff {incoming.id} from sre: {incoming.summary}", inc.id)
        await self.pause()
        logs = self.sim.get_logs(10)
        deploys, health = self.sim.deploy_history(), self.sim.health()
        self.emit("tool", "collect_context(logs, deploys, health, metrics)", inc.id)
        metrics = self._metric_summary(inc)
        q = " ".join(b["label"] for b in inc.breaches) + " " + " ".join(logs)
        similar = self.rag.search(q, k=2, kind="incident")
        self.emit("rag", "Similar past incidents: " + (", ".join(f"{h['id']} ({h['score']:.2f})" for h in similar) or "none"),
                  inc.id, hits=[{"id": h["id"], "title": h["title"], "score": h["score"]} for h in similar])
        await self.pause()

        handoff_lines = [f"handoff {h.from_agent}->{h.to_agent}: {h.summary}" for h in inc.handoffs]
        ctx_lines = (metrics + [f"log: {l}" for l in logs] + [f"deploy: {d}" for d in deploys]
                     + [f"health: {json.dumps(health)}"] + handoff_lines
                     + [f"past incident {h['id']}: {h['doc']['title']} - {h['doc'].get('root_cause', '')}" for h in similar]
                     + [f"breach: {b['label']}={b['value']}{b['unit']}" for b in inc.breaches])
        context = "\n".join(ctx_lines)

        # heuristic / mock hypotheses
        cause, conf = diagnose(context)
        ev = [l for l in logs if cause != "unknown" and any(w in l.lower() for w in
              ("oom", "heap", "release", "pool", "idle", "upstream", "retry", "conntrack", "econnreset"))][:3] or logs[-2:]
        ev = ev + [f"health: {json.dumps(health)}"] if cause in ("dependency_outage", "db_pool_exhaustion") else ev
        def hyp(key, c, evid):
            return {"root_cause_key": key, "title": CAUSE_TITLES[key], "explanation":
                    f"Evidence points to {CAUSE_TITLES[key].lower()}; see cited log lines and metric shape.",
                    "evidence": evid, "confidence": c, "proposed_fix": FIX_TEXT[key],
                    "suggested_action": action_for(key), "preventive_measures": PREVENT[key]}
        mock = {"timeline": [f"First breach: {inc.breaches[0]['label']} at {inc.breaches[0]['value']}{inc.breaches[0]['unit']}" if inc.breaches else "n/a",
                             "Observability escalated to SRE", "SRE: runbook/debug did not restore service",
                             "RCA: context reconstructed from logs, deploys, health, metrics"],
                "hypotheses": [hyp(cause if cause != "unknown" else "unknown", conf, ev)]
                + [hyp(k, 0.15 if cause != "unknown" else 0.1, [metrics[0]]) for k in related_causes(cause)]}
        system = ("You are a Root Cause Analysis agent. Reconstruct the incident and give up to 3 ranked hypotheses. "
                  "root_cause_key must be one of: " + ", ".join(CAUSE_TITLES) + ". Each evidence item MUST be copied "
                  "verbatim from the provided context (never invent evidence). suggested_action is one of: "
                  + ", ".join(ACTIONS) + " or null. JSON: {\"timeline\": [str], \"hypotheses\": [{\"root_cause_key\": str, "
                  "\"title\": str, \"explanation\": str, \"evidence\": [str], \"confidence\": 0-1, \"proposed_fix\": str, "
                  "\"suggested_action\": str|null, \"preventive_measures\": [str]}]}")
        res, degraded = await self.ask(inc.id, "rca_hypotheses", system, "Context:\n" + context, mock)
        hyps: list[Hypothesis] = []
        for h in res.get("hypotheses", [])[:3]:
            try:
                if h.get("suggested_action") not in ACTIONS:
                    h["suggested_action"] = None
                hyps.append(Hypothesis(**h))
            except Exception:
                continue
        if not hyps:
            hyps = [Hypothesis(**h) for h in mock["hypotheses"]]
        hyps.sort(key=lambda h: -h.confidence)
        inc.hypotheses = hyps
        all_ev = [e for h in hyps[:1] for e in h.evidence]
        gr = grounded_ratio(all_ev, context)
        inc.rca.update(timeline=res.get("timeline") or mock["timeline"], grounded_ratio=gr,
                       context=context, degraded=degraded)
        self.emit("step", "Timeline: " + " -> ".join(inc.rca["timeline"]), inc.id)
        top = hyps[0]
        self.emit("step", f"Top hypothesis: {top.title} (conf {top.confidence:.2f}); evidence grounded {gr:.0%}", inc.id)
        await self.pause()

        # LLM-as-judge (relevance 1-5 against the generator's ground-truth description)
        truth_title = CAUSE_TITLES.get(inc.truth_cause, inc.truth_cause)
        mock_score = 5 if top.root_cause_key == inc.truth_cause else (2 if top.root_cause_key != "unknown" else 1)
        jr, _ = await self.ask(inc.id, "judge_relevance",
                               "You grade root-cause hypotheses. Given the reference true cause and the top hypothesis, "
                               'score relevance 1 (wrong) to 5 (exact). JSON: {"score": 1-5, "rationale": str}',
                               f"Reference cause: {truth_title}\nHypothesis: {top.title}: {top.explanation}",
                               {"score": mock_score, "rationale": "keyword match against reference"})
        try:
            inc.rca["judge_score"] = max(1, min(5, int(jr.get("score", mock_score))))
        except (TypeError, ValueError):
            inc.rca["judge_score"] = mock_score
        inc.rca_at = now()
        inc.status = "awaiting_human"
        self.bus.save_incident(inc)
        self.handoff(inc, "human", f"Top hypothesis: {top.title} (conf {top.confidence:.2f}). Proposed: {top.proposed_fix}",
                     top.evidence or ["(no evidence cited)"], ["Reconstructed timeline", f"Ranked {len(hyps)} hypotheses"],
                     top.confidence, ["Approve proposed fix?", "Add a runbook entry for this failure mode?"],
                     "Approve/edit/reject hypothesis; optionally add a runbook entry so SRE can auto-fix next time")

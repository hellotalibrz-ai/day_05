import asyncio
import json

from ..config import settings
from ..llm import llm  # noqa
from ..models import Incident, now
from ..rag.store import store as _unused  # noqa
from ..synthetic.scenarios import ACTION_DESC, ACTIONS, CAUSE_TITLES, SAFE_AUTO
from .base import BaseAgent
from .heuristics import METRIC_PHRASE, action_for, diagnose

MATCH_MIN_BM25 = 9.0     # heuristic judge (mock / LLM-failure fallback): strong, clearly-separated top hit
MATCH_MARGIN = 1.8


def _heuristic_match(hits: list[dict]) -> bool:
    if not hits or hits[0]["bm25"] < MATCH_MIN_BM25:
        return False
    return len(hits) == 1 or hits[0]["bm25"] >= MATCH_MARGIN * hits[1]["bm25"]


class SREAgent(BaseAgent):
    name = "sre"

    def __init__(self, bus, sim, rag, cfg_thresholds):
        super().__init__(bus, sim)
        self.rag, self.th = rag, cfg_thresholds

    def _still_breaching(self) -> bool:
        m = self.sim.history[-1]
        return any(m[k] >= c["warn"] for k, c in self.th["metrics"].items())

    async def _execute_and_verify(self, inc: Incident, action: str, why: str) -> bool:
        self.emit("tool", f"EXECUTE {action}: {ACTION_DESC.get(action, action)} (simulated)", inc.id, action=action)
        self.sim.apply_action(action)
        inc.sre.setdefault("actions", []).append(action)
        for i in range(12):
            await asyncio.sleep(settings.tick_seconds)
            if not self._still_breaching():
                self.emit("step", f"VERIFY: metrics back under thresholds after {i + 1} ticks", inc.id)
                return True
        self.emit("step", "VERIFY failed: metrics still breaching after 12 ticks", inc.id)
        return False

    async def run(self, inc: Incident, incoming):
        inc.sre_ack_at = now()
        # evaluation-only ground truth (never fed to the model): did a curing runbook entry exist?
        inc.sre["_eval_fix_existed"] = any(r.get("action") and ACTIONS.get(r["action"]) == inc.truth_cause
                                           for r in self.rag.runbook)
        inc.status = "sre_investigating"
        self.bus.save_incident(inc)
        self.emit("step", f"Received handoff {incoming.id} from observability: {incoming.summary}", inc.id)
        await self.pause()

        # 1. gather symptoms (tool call) and query the runbook (RAG)
        logs = self.sim.get_logs(8)
        self.emit("tool", "get_logs(checkout-api, last 8)", inc.id, lines=logs)
        symptom_q = " ".join(METRIC_PHRASE[b["metric"]] for b in inc.breaches) + " " + " ".join(
            l for l in logs if not l.startswith(("INFO", "DEBUG")))
        hits = self.rag.search(symptom_q, k=3, kind="runbook")
        inc.sre["rag_hits"] = [{"id": h["id"], "score": h["score"], "action": h["doc"].get("action")} for h in hits]
        self.emit("rag", "Runbook search: " + (", ".join(f"{h['id']} ({h['score']:.2f})" for h in hits) or "no hits"),
                  inc.id, hits=[{"id": h["id"], "title": h["title"], "score": h["score"]} for h in hits])
        await self.pause()

        # 2. LLM judges whether a runbook entry matches
        top = hits[0] if hits else None
        good = _heuristic_match(hits)
        mock = {"match_id": top["id"] if good else None,
                "confidence": min(0.95, top["score"] * 2) if top else 0.0,
                "reasoning": "Top runbook hit clearly matches the observed symptom pattern." if good
                else "No runbook entry clearly covers this symptom pattern."}
        cand = "\n".join(f"- {h['id']}: {h['title']} | symptoms: {h['doc']['symptoms']} | fix: {h['doc']['fix']}" for h in hits)
        res, _ = await self.ask(inc.id, "runbook_match",
                                "You are an SRE agent. Decide whether ONE runbook entry matches the incident. Only pick an "
                                "entry if its symptoms clearly fit the evidence; otherwise null. "
                                'JSON: {"match_id": str|null, "confidence": 0-1, "reasoning": str}',
                                f"Breaches: {json.dumps(inc.breaches, default=str)[:900]}\nLogs:\n" + "\n".join(logs)
                                + f"\nCandidates:\n{cand or '(none)'}", mock)
        match_id = res.get("match_id")
        entry = next((h["doc"] for h in hits if h["id"] == match_id), None)
        inc.sre.update(match_id=match_id if entry else None, match_confidence=res.get("confidence"),
                       reasoning=res.get("reasoning"))
        self.emit("step", f"Runbook decision: {match_id if entry else 'NO MATCH'} - {res.get('reasoning', '')}", inc.id)
        await self.pause()

        actions_taken: list[str] = []
        evidence = [f"{b['label']}={b['value']}{b['unit']}" for b in inc.breaches[:3]] + logs[-2:]
        resolved = False
        if entry and entry.get("action"):
            self.emit("step", f"Applying runbook {entry['id']}: {entry['fix']}", inc.id)
            actions_taken.append(f"runbook {entry['id']} -> {entry['action']}")
            resolved = await self._execute_and_verify(inc, entry["action"], entry["id"])
            inc.sre["runbook_fix_ok"] = resolved
            if resolved:
                return await self._resolve(inc, f"Resolved via runbook {entry['id']}", evidence, actions_taken,
                                           0.9, "runbook")
            actions_taken.append(f"runbook {entry['id']} fix FAILED to restore metrics")
        elif entry:
            actions_taken.append(f"runbook {entry['id']} has no automated action - manual only")

        # 3. debug with tools
        self.emit("step", "Debugging: collecting deploy history and service health", inc.id)
        deploys, health = self.sim.deploy_history(), self.sim.health()
        self.emit("tool", "deploy_history()", inc.id, deploys=deploys)
        self.emit("tool", "health_check()", inc.id, health=health)
        ctx = "\n".join(logs + deploys + [json.dumps(health)])
        cause, conf = diagnose(ctx)
        mock = {"cause_key": cause, "confidence": conf,
                "suggested_action": action_for(cause), "reasoning": f"Evidence is consistent with {CAUSE_TITLES[cause]}."}
        res, _ = await self.ask(inc.id, "debug_diagnosis",
                                "You are an SRE agent debugging an incident. Pick the most likely cause_key from: "
                                + ", ".join(CAUSE_TITLES) + ". suggested_action must be one of: "
                                + ", ".join(ACTIONS) + " or null. "
                                'JSON: {"cause_key": str, "confidence": 0-1, "suggested_action": str|null, "reasoning": str}',
                                f"Logs:\n{chr(10).join(logs)}\nDeploys: {deploys}\nHealth: {health}", mock)
        cause, conf = res.get("cause_key", "unknown"), float(res.get("confidence") or 0)
        act = res.get("suggested_action")
        inc.sre.update(debug_cause=cause, debug_confidence=conf)
        self.emit("step", f"Debug diagnosis: {cause} (confidence {conf:.2f}) - {res.get('reasoning', '')}", inc.id)
        await self.pause()
        evidence += deploys[:1] + [f"health: {json.dumps(health)}"]
        actions_taken.append(f"debug: logs, deploy history, health check -> suspected {cause}")

        if act in SAFE_AUTO and conf >= 0.7 and act not in inc.sre.get("actions", []):
            self.emit("step", f"Safe-auto action permitted for debugged cause: {act}", inc.id)
            actions_taken.append(f"debug fix {act}")
            if await self._execute_and_verify(inc, act, "debug"):
                return await self._resolve(inc, f"Resolved by debugging: {CAUSE_TITLES.get(cause, cause)}",
                                           evidence, actions_taken, conf, "debug")
            actions_taken.append(f"debug fix {act} FAILED")

        # 4. escalate to RCA
        inc.status = "escalated_rca"
        inc.sre["escalated"] = True
        self.bus.save_incident(inc)
        self.handoff(inc, "rca",
                     f"Unresolved after runbook + debugging. Suspected: {CAUSE_TITLES.get(cause, cause)} "
                     f"(conf {conf:.2f}). No safe automated fix available.",
                     evidence, actions_taken, conf * 0.8,
                     ["What is the true root cause?", "Should a new runbook entry be created?"],
                     "Reconstruct timeline, rank root-cause hypotheses, route to human")

    async def _resolve(self, inc, summary, evidence, actions, conf, how):
        inc.status, inc.resolved_at, inc.resolved_by = "resolved", now(), "sre"
        inc.sre["resolved_via"] = how
        self.bus.save_incident(inc)
        self.handoff(inc, "human", summary + " (auto-remediated, no action required)", evidence, actions, conf,
                     ["Should the runbook be refined?"], "Review for awareness; no action required")

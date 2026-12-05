from ..config import load_thresholds
from ..models import Incident
from .base import BaseAgent
from .heuristics import METRIC_PHRASE


class ObservabilityAgent(BaseAgent):
    name = "observability"

    def __init__(self, bus, sim):
        super().__init__(bus, sim)
        self.cfg = load_thresholds()
        self.streak: dict[str, int] = {}
        self.first_breach_ts: dict[str, float] = {}

    def check(self, m: dict) -> list[dict]:
        """Pure threshold check. A metric must stay above `warn` for breach_ticks consecutive ticks."""
        need = self.cfg["breach_ticks"]
        out = []
        for k, c in self.cfg["metrics"].items():
            v = m[k]
            if v >= c["warn"]:
                self.streak[k] = self.streak.get(k, 0) + 1
                self.first_breach_ts.setdefault(k, m["_ts"])
            else:
                self.streak[k] = 0
                self.first_breach_ts.pop(k, None)
            if self.streak[k] >= need:
                out.append({"metric": k, "label": c["label"], "value": v, "threshold": c["warn"],
                            "critical": v >= c["crit"], "unit": c["unit"],
                            "first_breach_ts": self.first_breach_ts[k]})
        return out

    def reset(self):
        self.streak.clear()
        self.first_breach_ts.clear()

    async def escalate(self, inc: Incident):
        b = sorted(inc.breaches, key=lambda x: (not x["critical"], x["metric"]))
        facts = [f"{x['label']} = {x['value']}{x['unit']} (threshold {x['threshold']}{x['unit']}"
                 f"{', CRITICAL' if x['critical'] else ''}, sustained {self.cfg['breach_ticks']} ticks)" for x in b]
        self.emit("alert", f"Threshold breach: {'; '.join(facts)}", inc.id, breaches=b)
        await self.pause()
        sev = "critical" if any(x["critical"] for x in b) else "warning"
        mock = {"summary": f"{sev.upper()}: sustained threshold breach on "
                           + ", ".join(x["label"] for x in b) + ". Escalating to SRE for runbook triage."}
        res, _ = await self.ask(inc.id, "alert_summary",
                                "You are an Observability agent. Write a one-sentence incident summary (max 30 words) from "
                                'the breaches. JSON: {"summary": str}',
                                "Breaches:\n" + "\n".join(facts), mock)
        summary = str(res.get("summary") or mock["summary"])
        self.handoff(inc, "sre", summary, facts, ["Detected sustained threshold breach", "Opened incident " + inc.id],
                     0.9 if sev == "critical" else 0.75,
                     ["Is this a known failure mode?", "Was there a recent change?"],
                     "Search runbook for a matching fix and verify recovery")

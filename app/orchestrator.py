"""Engine: ticks the simulator, runs the observability check, drives incident pipelines, HITL review."""
import asyncio
import random
import time

from .agents.observability import ObservabilityAgent
from .agents.rca import RCAAgent
from .agents.sre import SREAgent
from .bus import Bus
from .config import load_thresholds, settings
from .models import Incident, now
from .rag.store import RagStore
from .synthetic.scenarios import ACTIONS, CAUSE_TITLES, SCENARIOS, Simulator


class Engine:
    def __init__(self):
        self.bus = Bus()
        self.sim = Simulator()
        self.rag = RagStore()
        th = load_thresholds()
        self.th = th
        self.obs = ObservabilityAgent(self.bus, self.sim)
        self.sre = SREAgent(self.bus, self.sim, self.rag, th)
        self.rca = RCAAgent(self.bus, self.sim, self.rag)
        self.incidents: dict[str, Incident] = {}
        self.counter = 0
        self.auto_next = 0.0
        self.tasks: set[asyncio.Task] = set()
        self.running = True

    # ---- helpers --------------------------------------------------------
    @property
    def open_incident(self) -> Incident | None:
        return next((i for i in self.incidents.values() if i.status not in ("resolved", "closed")), None)

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    def trigger(self, scenario_id: str) -> tuple[bool, str]:
        if scenario_id not in SCENARIOS:
            return False, "unknown scenario"
        if self.open_incident or self.sim.active:
            return False, "a fault or incident is already active - wait for it to finish"
        self.sim.inject(scenario_id)
        sc = SCENARIOS[scenario_id]
        self.bus.publish("system", "status", f"Synthetic scenario injected: {sc.name}", scenario=scenario_id)
        return True, sc.name

    # ---- main loop ------------------------------------------------------
    async def run(self):
        while self.running:
            m = self.sim.tick()
            self.bus.broadcast("metric", m)
            breaches = self.obs.check(m)
            if breaches and not self.open_incident:
                self.open_incident_for(breaches)
            self._housekeeping()
            if settings.auto_run_seconds > 0 and not self.sim.active and not self.open_incident and time.time() >= self.auto_next:
                self.auto_next = time.time() + settings.auto_run_seconds
                self.trigger(random.choice(list(SCENARIOS)))
            await asyncio.sleep(settings.tick_seconds)

    def _housekeeping(self):
        # missed fault: fault active 60+ ticks but never detected (false negative)
        if self.sim.fault_active and not self.open_incident and self.sim.fault_t > 60 and self.sim.injected:
            self.sim.injected[-1]["missed"] = True
            self.sim.clear()
        if not self.sim.active and not self.open_incident:
            pass

    def open_incident_for(self, breaches: list[dict]):
        self.counter += 1
        inc = Incident(id=f"INC-{self.counter:03d}",
                       scenario_id=self.sim.active.id if self.sim.fault_active else "none",
                       truth_cause=self.sim.active.truth_cause if self.sim.fault_active else "none",
                       opened_at=now(),
                       fault_started_at=self.sim.fault_started_at if self.sim.fault_active else now(),
                       breaches=breaches)
        self.incidents[inc.id] = inc
        if self.sim.injected and self.sim.fault_active:
            self.sim.injected[-1]["detected"] = True
            self.sim.injected[-1]["incident"] = inc.id
        self.bus.save_incident(inc)
        self.bus.publish("observability", "status", f"Incident {inc.id} opened", inc.id)
        self.spawn(self.pipeline(inc))

    async def pipeline(self, inc: Incident):
        try:
            await self.obs.escalate(inc)
            await self.sre.run(inc, inc.handoffs[-1])
            if inc.status == "escalated_rca":
                await self.rca.run(inc, inc.handoffs[-1])
        except Exception as e:  # never let one incident kill the engine
            self.bus.publish("system", "error", f"Pipeline error: {type(e).__name__}: {e}", inc.id)
        finally:
            if inc.status == "resolved":
                self.obs.reset()
                self.bus.publish("system", "status", f"Incident {inc.id} auto-resolved by SRE", inc.id)
            self.bus.save_incident(inc)

    # ---- human in the loop -----------------------------------------------
    def review(self, incident_id: str, decision: str, notes: str = "", root_cause_key: str | None = None,
               action: str | None = None) -> dict:
        inc = self.incidents.get(incident_id)
        if not inc or inc.status != "awaiting_human":
            raise ValueError("incident is not awaiting human review")
        if decision not in ("approve", "edit", "reject"):
            raise ValueError("decision must be approve|edit|reject")
        top = inc.hypotheses[0] if inc.hypotheses else None
        final_cause = root_cause_key or (top.root_cause_key if top else "unknown")
        final_action = action or (top.suggested_action if top and decision != "reject" else None)
        if decision == "reject" and not action:
            final_action = None
        cured = bool(final_action and self.sim.apply_action(final_action))
        if not cured:
            self.sim.clear()   # human fixed it manually
        self.obs.reset()
        inc.status, inc.resolved_at, inc.resolved_by = "closed", now(), "human"
        inc.review = {"decision": decision, "notes": notes, "root_cause_key": final_cause, "action": final_action,
                      "at": now(), "cured_by_action": cured}
        self.rag.add_incident_report({
            "id": inc.id, "title": f"{CAUSE_TITLES.get(final_cause, final_cause)} ({inc.id})",
            "symptoms": " ".join(b["label"] for b in inc.breaches),
            "root_cause": CAUSE_TITLES.get(final_cause, final_cause),
            "resolution": (top.proposed_fix if top else "") + " " + notes})
        self.bus.save_incident(inc)
        self.bus.publish("human", "status", f"Human {decision}d RCA for {inc.id}: {CAUSE_TITLES.get(final_cause, final_cause)}",
                         inc.id, review=inc.review)
        return inc.review

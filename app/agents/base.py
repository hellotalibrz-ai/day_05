import asyncio
import json

from ..bus import Bus
from ..config import settings
from ..llm import LLMError, llm
from ..models import Handoff


class BaseAgent:
    name = "agent"

    def __init__(self, bus: Bus, sim):
        self.bus, self.sim = bus, sim

    def emit(self, type_: str, msg: str, incident_id=None, **data):
        return self.bus.publish(self.name, type_, msg, incident_id, **data)

    async def pause(self):
        await asyncio.sleep(settings.step_delay)

    async def ask(self, incident_id, purpose: str, system: str, user: str, mock_result: dict) -> tuple[dict, bool]:
        """LLM JSON call off the event loop. On failure emits an error event and falls back to the
        heuristic result (degraded=True) so the pipeline keeps moving."""
        n0 = len(llm.calls)
        try:
            res = await asyncio.to_thread(llm.json, self.name, purpose, system, user, mock_result=mock_result)
            c = llm.calls[-1] if len(llm.calls) > n0 else None
            self.emit("llm", f"LLM {purpose}: {c.latency_ms:.0f}ms, {c.tokens_in}+{c.tokens_out} tok"
                      + (" (mock)" if c and c.mock else ""), incident_id, purpose=purpose)
            return res, False
        except (LLMError, ValueError) as e:
            self.emit("error", f"LLM {purpose} failed ({str(e)[:140]}). Falling back to heuristic.",
                      incident_id, purpose=purpose)
            return mock_result, True

    def handoff(self, incident, to: str, summary: str, evidence: list[str], actions: list[str],
                confidence: float, questions: list[str], next_step: str) -> Handoff:
        h = Handoff(incident_id=incident.id, from_agent=self.name, to_agent=to, summary=summary,
                    evidence=evidence or ["(none)"], actions_taken=actions,
                    confidence=round(max(0.0, min(1.0, confidence)), 2),
                    open_questions=questions, recommended_next_step=next_step)
        incident.handoffs.append(h)
        self.bus.save_handoff(h)
        self.emit("handoff", f"HANDOFF {self.name} -> {to}: {summary}", incident.id, handoff=h.model_dump())
        return h

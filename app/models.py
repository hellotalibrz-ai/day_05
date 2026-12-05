from __future__ import annotations

import time
import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

AgentName = Literal["observability", "sre", "rca", "human"]


def now() -> float:
    return time.time()


class Handoff(BaseModel):
    """Structured, schema-validated handoff between agents."""
    id: str = Field(default_factory=lambda: "H-" + uuid.uuid4().hex[:6])
    incident_id: str
    from_agent: AgentName
    to_agent: AgentName
    timestamp: float = Field(default_factory=now)
    summary: str = Field(min_length=5)
    evidence: list[str] = Field(min_length=1)
    actions_taken: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    open_questions: list[str] = Field(default_factory=list)
    recommended_next_step: str = Field(min_length=3)

    def completeness(self) -> float:
        """Fraction of fields that carry real content (KPI)."""
        checks = [bool(self.summary), bool(self.evidence), bool(self.actions_taken),
                  self.confidence > 0, bool(self.open_questions), bool(self.recommended_next_step)]
        return sum(checks) / len(checks)


class Hypothesis(BaseModel):
    root_cause_key: str
    title: str
    explanation: str
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    proposed_fix: str = ""
    suggested_action: Optional[str] = None
    preventive_measures: list[str] = Field(default_factory=list)


class Event(BaseModel):
    id: int = 0
    ts: float = Field(default_factory=now)
    incident_id: Optional[str] = None
    agent: str
    type: str  # step | tool | rag | llm | handoff | error | status | alert
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class Incident(BaseModel):
    id: str
    scenario_id: str            # ground truth label (never shown to agents)
    truth_cause: str            # ground truth root cause key
    opened_at: float
    fault_started_at: float
    status: str = "detected"    # detected|sre_investigating|resolved|escalated_rca|awaiting_human|closed
    breaches: list[dict] = Field(default_factory=list)
    handoffs: list[Handoff] = Field(default_factory=list)
    timeline: list[dict] = Field(default_factory=list)
    sre_ack_at: Optional[float] = None
    resolved_at: Optional[float] = None
    resolved_by: Optional[str] = None   # sre | human
    sre: dict[str, Any] = Field(default_factory=dict)
    rca: dict[str, Any] = Field(default_factory=dict)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    review: Optional[dict] = None
    rca_at: Optional[float] = None
    rca_started_at: Optional[float] = None

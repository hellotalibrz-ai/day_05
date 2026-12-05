import asyncio

import pytest
from pydantic import ValidationError

from app import kpi as kpi_mod
from app.agents.observability import ObservabilityAgent
from app.agents.rca import grounded_ratio
from app.agents.sre import _heuristic_match
from app.agents.heuristics import METRIC_PHRASE
from app.models import Handoff
from app.orchestrator import Engine
from app.rag.store import RagStore
from app.synthetic.scenarios import SCENARIOS, Simulator


def test_handoff_schema_valid_and_invalid():
    h = Handoff(incident_id="INC-1", from_agent="sre", to_agent="rca", summary="unresolved issue",
                evidence=["log line"], confidence=0.7, recommended_next_step="do RCA")
    assert 0 < h.completeness() <= 1
    for bad in ({"confidence": 1.5}, {"evidence": []}, {"summary": ""}, {"from_agent": "bob"}):
        kw = dict(incident_id="INC-1", from_agent="sre", to_agent="rca", summary="unresolved issue",
                  evidence=["x"], confidence=0.5, recommended_next_step="next")
        kw.update(bad)
        with pytest.raises(ValidationError):
            Handoff(**kw)


def _run_ticks(sim, obs, n):
    out = []
    for _ in range(n):
        out = obs.check(sim.tick())
    return out


def test_threshold_requires_sustained_breach_and_ignores_blip():
    sim = Simulator()
    obs = ObservabilityAgent(None, sim)
    sim.inject("transient_blip")
    assert [b for _ in range(6) for b in obs.check(sim.tick())] == []   # 2-tick spike < breach_ticks
    sim2 = Simulator(); obs2 = ObservabilityAgent(None, sim2)
    sim2.inject("db_pool_exhaustion")
    b = _run_ticks(sim2, obs2, 14)
    assert {x["metric"] for x in b} >= {"db_pool_util_pct"}


def _hits(rag, sid):
    sc = SCENARIOS[sid]
    q = " ".join(METRIC_PHRASE[k] for k in sc.peaks) + " " + " ".join(l for l in sc.logs if not l.startswith(("INFO", "DEBUG")))
    return rag.search(q, 3, "runbook")


@pytest.mark.parametrize("sid,expected", [("memory_leak", "RB-001"), ("bad_deploy", "RB-002"), ("db_pool_exhaustion", "RB-003")])
def test_known_scenarios_match_runbook(sid, expected):
    hits = _hits(RagStore(), sid)
    assert _heuristic_match(hits) and hits[0]["id"] == expected


@pytest.mark.parametrize("sid", ["dependency_outage", "conntrack_exhaustion"])
def test_unknown_scenarios_miss_runbook(sid):
    assert not _heuristic_match(_hits(RagStore(), sid))


def test_runbook_update_reindexes_immediately():
    rag = RagStore()
    assert not _heuristic_match(_hits(rag, "conntrack_exhaustion"))
    e = rag.add_runbook_entry("Conntrack table full", "nf_conntrack table full dropping packet ECONNRESET to multiple upstreams",
                              "Raise nf_conntrack_max and flush entries", "raise_conntrack_limit")
    hits = _hits(rag, "conntrack_exhaustion")
    assert _heuristic_match(hits) and hits[0]["id"] == e["id"]
    assert RagStore().get(e["id"])  # persisted to yaml


def test_kpi_math_and_status():
    k = kpi_mod.kpi("x", "X", [1, 0, 1, 1], unit="%", target=70, scale=100, dec=0)
    assert k["value"] == 75 and k["status"] == "pass" and k["spark"][-1] == 75 and len(k["spark"]) == 4
    assert kpi_mod.kpi("y", "Y", [10, 30], target=15, direction="<=")["status"] == "fail"
    assert kpi_mod.kpi("z", "Z", [])["status"] == "na"


def test_grounding_detects_invented_evidence():
    ctx = "log: ERROR kubelet: container checkout-api-7f9 OOMKilled (restart 3)\nmetric memory_pct: peak=97.0"
    assert grounded_ratio(["ERROR kubelet: container checkout-api-7f9 OOMKilled (restart 3)"], ctx) == 1.0
    assert grounded_ratio(["disk /dev/sda1 failed with SMART errors"], ctx) == 0.0


async def _wait(cond, timeout=30):
    for _ in range(int(timeout / 0.02)):
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timeout")


def test_end_to_end_routing_and_hitl_learning():
    async def scenario():
        e = Engine()
        loop = asyncio.create_task(e.run())
        # known fix -> SRE resolves
        assert e.trigger("db_pool_exhaustion")[0]
        await _wait(lambda: any(i.status == "resolved" for i in e.incidents.values()))
        inc = e.incidents["INC-001"]
        assert inc.resolved_by == "sre" and inc.sre["match_id"] == "RB-003"
        await _wait(lambda: not e.sim.active)
        # unknown -> RCA -> human
        assert e.trigger("conntrack_exhaustion")[0]
        await _wait(lambda: e.incidents.get("INC-002") and e.incidents["INC-002"].status == "awaiting_human")
        inc2 = e.incidents["INC-002"]
        assert [h.to_agent for h in inc2.handoffs] == ["sre", "rca", "human"]
        assert inc2.hypotheses[0].root_cause_key == "conntrack_exhaustion"
        # human approves and teaches the runbook
        e.rag.add_runbook_entry("Conntrack table full", "nf_conntrack table full dropping packet ECONNRESET to multiple upstreams",
                                "Raise nf_conntrack_max", "raise_conntrack_limit")
        e.review("INC-002", "approve", "ok")
        await _wait(lambda: not e.sim.active)
        # repeat -> SRE now auto-resolves
        assert e.trigger("conntrack_exhaustion")[0]
        await _wait(lambda: e.incidents.get("INC-003") and e.incidents["INC-003"].status in ("resolved", "awaiting_human"))
        assert e.incidents["INC-003"].status == "resolved" and e.incidents["INC-003"].sre["match_id"]
        k = kpi_mod.compute(e)
        assert k["summary"]["incidents"] == 3
        for h in (h for i in e.incidents.values() for h in i.handoffs):
            Handoff.model_validate(h.model_dump())
        e.running = False
        loop.cancel()
    asyncio.run(scenario())

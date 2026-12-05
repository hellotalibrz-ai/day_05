"""KPI evaluation for the three agents, grouped into system / process / quality.
Ground truth comes from the synthetic generator (hidden from agents)."""
from .llm import llm
from .synthetic.scenarios import ACTIONS


def kpi(id_, name, samples, *, unit="", target=None, direction=">=", agg="mean", help_="", scale=1.0, dec=2):
    samples = [float(s) * scale for s in samples]
    spark = []
    for i in range(1, len(samples) + 1):
        w = samples[:i]
        spark.append(sum(w) if agg == "sum" else sum(w) / len(w))
    value = spark[-1] if spark else None
    status = "na"
    if value is not None and target is not None:
        status = "pass" if (value >= target if direction == ">=" else value <= target) else "fail"
    return {"id": id_, "name": name, "value": None if value is None else round(value, dec), "unit": unit,
            "target": target, "direction": direction, "status": status, "n": len(samples),
            "spark": [round(s, dec) for s in spark[-40:]], "help": help_}


def _llm_group(agent: str):
    calls = [c for c in llm.calls if c.agent == agent]
    ok = [c for c in calls if c.ok]
    return [
        kpi("lat", "LLM latency / call", [c.latency_ms for c in ok], unit="ms", target=6000, direction="<=", help_="Mean model round-trip time (mock mode ~5ms)", dec=0),
        kpi("tok", "Tokens / call", [c.tokens_in + c.tokens_out for c in ok], unit="tok", target=4000, direction="<=", help_="Input + output tokens", dec=0),
        kpi("cost", "Cost / call", [c.cost for c in ok], unit="$", target=0.03, direction="<=", help_="Priced via PRICE_IN_PER_M / PRICE_OUT_PER_M", dec=4),
        kpi("err", "LLM error rate", [0 if c.ok else 1 for c in calls], unit="%", target=5, direction="<=", scale=100, help_="Failed calls after retries / timeouts / rate limits", dec=1),
    ]


def compute(engine) -> dict:
    incs = sorted(engine.incidents.values(), key=lambda i: i.opened_at)
    inj = engine.sim.injected
    real = [x for x in inj if not x["benign"]]
    blips = [x for x in inj if x["benign"]]
    true_incs = [i for i in incs if i.truth_cause != "none"]
    false_incs = [i for i in incs if i.truth_cause == "none"]

    def ho(inc, frm):
        return next((h for h in inc.handoffs if h.from_agent == frm), None)

    sre_incs = [i for i in incs if ho(i, "observability")]
    obs_h = [h for i in incs for h in i.handoffs if h.from_agent == "observability"]
    sre_h = [h for i in incs for h in i.handoffs if h.from_agent == "sre"]
    rca_h = [h for i in incs for h in i.handoffs if h.from_agent == "rca"]

    # ---- observability
    det_delay = [i.opened_at - i.fault_started_at for i in true_incs]
    esc_time = [ho(i, "observability").timestamp - i.opened_at for i in incs if ho(i, "observability")]
    obs = {
        "system": _llm_group("observability"),
        "process": [
            kpi("delay", "Detection delay", det_delay, unit="s", target=25, direction="<=", help_="Fault start -> incident opened (includes sustained-breach window)", dec=1),
            kpi("esc", "Escalation time", esc_time, unit="s", target=10, direction="<=", help_="Incident opened -> SRE handoff emitted", dec=1),
            kpi("hc", "Handoff completeness", [h.completeness() for h in obs_h], unit="%", target=90, scale=100, help_="Share of handoff fields populated", dec=0),
        ],
        "quality": [
            kpi("recall", "Detection recall", [1 if x.get("detected") else 0 for x in real if x.get("detected") or x.get("missed")], unit="%", target=95, scale=100, help_="Injected faults detected / injected faults (in-flight excluded)", dec=0),
            kpi("prec", "Detection precision", [1 if i.truth_cause != "none" else 0 for i in incs], unit="%", target=95, scale=100, help_="Incidents opened for real faults / all incidents opened", dec=0),
            None,
        ],
    }
    obs["quality"][2] = kpi("fp", "False alarms", [1 for _ in false_incs] if false_incs else ([0] if blips or incs else []),
                            unit="", target=0, direction="<=", agg="sum",
                            help_="Incidents opened with no real fault (transient blips, noise)", dec=0)

    # ---- SRE
    mtta = [i.sre_ack_at - ho(i, "observability").timestamp for i in sre_incs if i.sre_ack_at]
    mttr = [i.resolved_at - i.opened_at for i in sre_incs if i.resolved_by == "sre" and i.resolved_at]
    hit = [1 if i.sre.get("match_id") else 0 for i in sre_incs if i.sre]
    auto = [1 if i.resolved_by == "sre" else 0 for i in sre_incs if i.status in ("resolved", "awaiting_human", "closed", "escalated_rca")]
    esc = [i for i in sre_incs if i.sre.get("escalated")]
    esc_ok = [1 if not i.sre.get("_eval_fix_existed") else 0 for i in esc]
    fixes = [1 if i.sre.get("runbook_fix_ok") else 0 for i in sre_incs if "runbook_fix_ok" in i.sre]
    with_fix = [i for i in sre_incs if i.sre.get("_eval_fix_existed") is not None and i.sre.get("_eval_fix_existed") and i.sre.get("rag_hits")]
    p1 = [1 if ACTIONS.get(i.sre["rag_hits"][0].get("action")) == i.truth_cause else 0 for i in with_fix]
    sre = {
        "system": _llm_group("sre"),
        "process": [
            kpi("mtta", "MTTA (ack)", mtta, unit="s", target=5, direction="<=", help_="Observability handoff -> SRE starts work", dec=2),
            kpi("mttr", "MTTR (auto-resolved)", mttr, unit="s", target=60, direction="<=", help_="Incident opened -> verified recovery, SRE-resolved only", dec=1),
            kpi("hit", "Runbook hit rate", hit, unit="%", target=50, scale=100, help_="Incidents where a runbook entry was selected", dec=0),
            kpi("auto", "Auto-resolution rate", auto, unit="%", target=50, scale=100, help_="Incidents resolved without escalation", dec=0),
            kpi("hc", "Handoff completeness", [h.completeness() for h in sre_h], unit="%", target=90, scale=100, dec=0),
        ],
        "quality": [
            kpi("fix", "Runbook fix success", fixes, unit="%", target=90, scale=100, help_="Runbook-applied fixes that restored metrics", dec=0),
            kpi("p1", "Retrieval precision@1", p1, unit="%", target=90, scale=100, help_="When a curing runbook entry exists, was it ranked #1?", dec=0),
            kpi("escok", "Escalation correctness", esc_ok, unit="%", target=90, scale=100, help_="Escalations where no runbook fix actually existed", dec=0),
        ],
    }

    # ---- RCA
    rca_incs = [i for i in incs if i.hypotheses]
    t2h = [i.rca_at - i.rca_started_at for i in rca_incs if i.rca_at and i.rca_started_at]
    rev = [i for i in rca_incs if i.review]
    top1 = [1 if i.hypotheses[0].root_cause_key == i.truth_cause else 0 for i in rca_incs]
    top3 = [1 if any(h.root_cause_key == i.truth_cause for h in i.hypotheses[:3]) else 0 for i in rca_incs]
    rca = {
        "system": _llm_group("rca"),
        "process": [
            kpi("t2h", "Time to hypothesis", t2h, unit="s", target=60, direction="<=", help_="RCA handoff received -> hypotheses delivered", dec=1),
            kpi("appr", "HITL approval rate", [1 if i.review["decision"] == "approve" else 0 for i in rev], unit="%", target=70, scale=100, help_="Human approved the top hypothesis unchanged", dec=0),
            kpi("ovr", "HITL override rate", [1 if i.review["decision"] != "approve" else 0 for i in rev], unit="%", target=30, direction="<=", scale=100, help_="Human edited or rejected the hypothesis", dec=0),
            kpi("hc", "Handoff completeness", [h.completeness() for h in rca_h], unit="%", target=90, scale=100, dec=0),
        ],
        "quality": [
            kpi("top1", "Root-cause accuracy (top-1)", top1, unit="%", target=80, scale=100, help_="Top hypothesis == injected ground-truth cause", dec=0),
            kpi("top3", "Root-cause accuracy (top-3)", top3, unit="%", target=90, scale=100, dec=0),
            kpi("judge", "Hypothesis relevance (judge)", [i.rca["judge_score"] for i in rca_incs if "judge_score" in i.rca], unit="/5", target=4, help_="LLM-as-judge 1-5 vs reference cause", dec=2),
            kpi("ground", "Evidence grounding", [i.rca["grounded_ratio"] for i in rca_incs if "grounded_ratio" in i.rca], unit="%", target=90, scale=100, help_="Cited evidence traceable to supplied context", dec=0),
            kpi("hall", "Hallucination rate", [1 - i.rca["grounded_ratio"] for i in rca_incs if "grounded_ratio" in i.rca], unit="%", target=10, direction="<=", scale=100, help_="Evidence items not found in context", dec=0),
        ],
    }
    total_cost = sum(c.cost for c in llm.calls)
    return {"agents": {"observability": obs, "sre": sre, "rca": rca},
            "summary": {"incidents": len(incs), "injected": len(inj), "llm_calls": len(llm.calls),
                        "tokens": sum(c.tokens_in + c.tokens_out for c in llm.calls), "cost_usd": round(total_cost, 4),
                        "auto_resolved": sum(1 for i in incs if i.resolved_by == "sre"),
                        "mock": llm.mock}}

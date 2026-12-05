"""Deterministic fallbacks used by MOCK_LLM mode and when the real LLM call fails."""
from ..synthetic.scenarios import ACTIONS, CAUSE_TITLES

METRIC_PHRASE = {
    "cpu_pct": "cpu utilization high",
    "memory_pct": "memory utilization climbing high heap growth",
    "latency_p95_ms": "latency p95 high",
    "error_rate_pct": "error rate spike",
    "queue_depth": "queue depth growing",
    "db_pool_util_pct": "database connection pool saturated utilization",
}


def diagnose(text: str) -> tuple[str, float]:
    t = text.lower()
    rules = [
        ("conntrack_exhaustion", ["conntrack"], 0.9),
        ("memory_leak", ["oomkilled", "heap usage", "gc overhead"], 0.88),
        ("db_pool_exhaustion", ["timeout waiting for connection", "idle in transaction"], 0.9),
        ("dependency_outage", ["upstream connect timeout", "payments-gateway\": \"down", "payments-gateway': 'down", "retry storm"], 0.85),
        ("bad_deploy", ["release 2.14.0", "deployed 6m ago", "rollout v2.14.0"], 0.87),
    ]
    for cause, keys, conf in rules:
        if any(k in t for k in keys):
            return cause, conf
    return "unknown", 0.3


def related_causes(top: str) -> list[str]:
    order = ["dependency_outage", "bad_deploy", "db_pool_exhaustion", "memory_leak", "conntrack_exhaustion"]
    return [c for c in order if c != top][:2]


def action_for(cause: str) -> str | None:
    for a, c in ACTIONS.items():
        if c == cause:
            return a
    return None

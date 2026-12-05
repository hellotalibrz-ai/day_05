"""Synthetic fault scenarios + seeded metric simulator (all data is fabricated)."""
import random
import time
from collections import deque
from dataclasses import dataclass, field

BASE = {"cpu_pct": 42, "memory_pct": 55, "latency_p95_ms": 180, "error_rate_pct": 0.4,
        "queue_depth": 40, "db_pool_util_pct": 45}
NOISE = {"cpu_pct": 3, "memory_pct": 1.2, "latency_p95_ms": 18, "error_rate_pct": 0.12,
         "queue_depth": 9, "db_pool_util_pct": 3}
CLIPS = {"cpu_pct": (0, 100), "memory_pct": (0, 100), "db_pool_util_pct": (0, 100),
         "error_rate_pct": (0, 100), "latency_p95_ms": (20, 5000), "queue_depth": (0, 5000)}

# simulated remediation action -> the root cause it actually cures (ground truth, hidden from agents)
ACTIONS = {
    "restart_service": "memory_leak",
    "rollback_deploy": "bad_deploy",
    "scale_db_pool": "db_pool_exhaustion",
    "enable_circuit_breaker": "dependency_outage",
    "raise_conntrack_limit": "conntrack_exhaustion",
}
ACTION_DESC = {
    "restart_service": "Rolling restart of checkout-api pods",
    "rollback_deploy": "Roll back checkout-api to previous release",
    "scale_db_pool": "Increase DB pool size +50% and kill idle-in-transaction sessions",
    "enable_circuit_breaker": "Enable circuit breaker + fallback for upstream dependency",
    "raise_conntrack_limit": "Raise net.netfilter.nf_conntrack_max and flush stale entries",
}
# actions the SRE agent may apply on its own from debugging evidence (without a runbook entry)
SAFE_AUTO = {"restart_service", "rollback_deploy", "scale_db_pool"}
CAUSE_TITLES = {
    "memory_leak": "Memory leak in checkout-api",
    "bad_deploy": "Regression introduced by recent deploy",
    "db_pool_exhaustion": "Database connection pool exhaustion",
    "dependency_outage": "Downstream dependency (payments-gateway) outage",
    "conntrack_exhaustion": "Kernel conntrack table exhaustion on nodes",
    "unknown": "Unknown",
}


@dataclass
class Scenario:
    id: str
    name: str
    truth_cause: str
    ramp: int
    peaks: dict
    logs: list
    deploys: list
    health: dict
    benign: bool = False


SCENARIOS: dict[str, Scenario] = {s.id: s for s in [
    Scenario("memory_leak", "Memory leak", "memory_leak", 14,
             {"memory_pct": 97, "latency_p95_ms": 520, "cpu_pct": 62},
             ["WARN  jvm: GC overhead high, 38% of time in GC",
              "WARN  heap usage 94% after full GC, retained set growing (cache.SessionStore)",
              "ERROR kubelet: container checkout-api-7f9 OOMKilled (restart 3)"],
             ["v2.13.9 deployed 3d ago (no recent change)"],
             {"checkout-api": "DEGRADED", "payments-gateway": "OK", "postgres": "OK"}),
    Scenario("bad_deploy", "Bad deploy regression", "bad_deploy", 5,
             {"error_rate_pct": 9.5, "latency_p95_ms": 760},
             ["ERROR checkout-api: NullPointerException in PromoService.apply (release 2.14.0)",
              "ERROR http 500 /api/checkout count=412/min, started 6 min ago",
              "INFO  deploy: rollout v2.14.0 completed 6 min ago"],
             ["v2.14.0 deployed 6m ago by ci-bot (checkout-api)", "v2.13.9 deployed 3d ago"],
             {"checkout-api": "DEGRADED", "payments-gateway": "OK", "postgres": "OK"}),
    Scenario("db_pool_exhaustion", "DB connection pool exhaustion", "db_pool_exhaustion", 8,
             {"db_pool_util_pct": 99, "queue_depth": 820, "latency_p95_ms": 1100, "error_rate_pct": 3.2},
             ["ERROR hikari: timeout waiting for connection from pool (30000ms)",
              "WARN  postgres: 212 sessions idle in transaction > 5 min",
              "WARN  db pool utilization 99%, 0 idle connections"],
             ["v2.13.9 deployed 3d ago (no recent change)"],
             {"checkout-api": "DEGRADED", "payments-gateway": "OK", "postgres": "SATURATED"}),
    Scenario("dependency_outage", "Downstream dependency outage", "dependency_outage", 6,
             {"error_rate_pct": 14, "latency_p95_ms": 1300, "queue_depth": 640},
             ["ERROR payments-gateway: upstream connect timeout after 5000ms (503)",
              "WARN  retry storm: 9.4k retries/min to payments-gateway.partner.example",
              "ERROR circuit breaker not configured for payments-gateway client"],
             ["v2.13.9 deployed 3d ago (no recent change)"],
             {"checkout-api": "DEGRADED", "payments-gateway": "DOWN", "postgres": "OK"}),
    Scenario("conntrack_exhaustion", "Novel: conntrack table exhaustion", "conntrack_exhaustion", 9,
             {"error_rate_pct": 6.5, "latency_p95_ms": 640, "queue_depth": 380},
             ["kernel: nf_conntrack: table full, dropping packet",
              "WARN  sporadic ECONNRESET to multiple upstreams (cpu normal, memory normal)",
              "INFO  node-exporter: nf_conntrack_count 262144 / nf_conntrack_max 262144"],
             ["v2.13.9 deployed 3d ago (no recent change)"],
             {"checkout-api": "DEGRADED", "payments-gateway": "OK", "postgres": "OK"}),
    Scenario("transient_blip", "Benign transient CPU blip", "none", 1,
             {"cpu_pct": 96}, ["INFO  cron: nightly compaction job started"],
             ["v2.13.9 deployed 3d ago (no recent change)"],
             {"checkout-api": "OK", "payments-gateway": "OK", "postgres": "OK"}, benign=True),
]}

NORMAL_LOGS = ["INFO  checkout-api: request served 200 in 112ms", "INFO  health: liveness probe ok",
               "DEBUG cache: hit ratio 0.93", "INFO  scheduler: tick"]


class Simulator:
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.t = 0
        self.active: Scenario | None = None
        self.fault_t = 0
        self.fault_started_at = 0.0
        self.mitigated_t: int | None = None
        self.blip_left = 0
        self.history: deque = deque(maxlen=300)
        self.injected: list[dict] = []   # ground truth log of every injection
        self.last_effect = 0.0

    # --- control ---------------------------------------------------------
    @property
    def fault_active(self) -> bool:
        return self.active is not None and not self.active.benign

    def inject(self, scenario_id: str) -> bool:
        if self.active is not None:
            return False
        sc = SCENARIOS[scenario_id]
        self.active, self.fault_t, self.mitigated_t = sc, 0, None
        self.fault_started_at = time.time()
        self.blip_left = 2 if sc.benign else 0
        self.injected.append({"scenario": sc.id, "cause": sc.truth_cause, "tick": self.t,
                              "ts": self.fault_started_at, "benign": sc.benign})
        return True

    def apply_action(self, action: str) -> bool:
        """Simulated remediation. Cures only if it matches the hidden true cause."""
        if self.fault_active and ACTIONS.get(action) == self.active.truth_cause and self.mitigated_t is None:
            self.mitigated_t = self.fault_t
            return True
        return False

    def clear(self):
        self.active, self.mitigated_t = None, None

    # --- metrics ---------------------------------------------------------
    def tick(self) -> dict:
        self.t += 1
        m = {k: BASE[k] + self.rng.gauss(0, NOISE[k]) for k in BASE}
        sc = self.active
        if sc:
            self.fault_t += 1
            if sc.benign:
                if self.blip_left > 0:
                    for k, peak in sc.peaks.items():
                        m[k] = peak + self.rng.gauss(0, 1)
                    self.blip_left -= 1
                else:
                    self.clear()
            else:
                ramp = min(1.0, self.fault_t / sc.ramp)
                mit = 1.0
                if self.mitigated_t is not None:
                    mit = max(0.0, 1 - (self.fault_t - self.mitigated_t) / 5)
                eff = ramp * mit
                self.last_effect = eff
                for k, peak in sc.peaks.items():
                    m[k] = BASE[k] + (peak - BASE[k]) * eff + self.rng.gauss(0, NOISE[k] * 1.5)
                if self.mitigated_t is not None and mit <= 0:
                    self.clear()
        for k, (lo, hi) in CLIPS.items():
            m[k] = round(min(hi, max(lo, m[k])), 2)
        m["_t"] = self.t
        m["_ts"] = time.time()
        self.history.append(m)
        return m

    # --- tools the SRE/RCA agents may call --------------------------------
    def get_logs(self, n: int = 8) -> list[str]:
        lines = [self.rng.choice(NORMAL_LOGS) for _ in range(max(0, n - 3))]
        if self.active and not self.active.benign:
            lines += self.active.logs
        return lines[-n:]

    def deploy_history(self) -> list[str]:
        return list(self.active.deploys) if self.active else ["v2.13.9 deployed 3d ago"]

    def health(self) -> dict:
        return dict(self.active.health) if self.active else {"checkout-api": "OK", "payments-gateway": "OK", "postgres": "OK"}

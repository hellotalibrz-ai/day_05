"""Local RAG index (BM25, pure Python - no embedding model download, works offline).

Two collections share one index: `runbook` entries (editable, persisted to data/runbook.yaml)
and `incident` reports (seed past incidents + RCA reports added as incidents close).
"""
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass

import yaml

from ..config import settings

STOP = set("the a an of to in on and or is are was were be for with at by from as it this that has have had not no".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) > len(suf) + 3:
                t = t[: -len(suf)]
                break
        out.append(t)
    return out


@dataclass
class Doc:
    id: str
    kind: str       # runbook | incident
    title: str
    text: str       # searchable text
    meta: dict


class RagStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.docs: list[Doc] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avg = 1.0
        self.runbook: list[dict] = []
        self.kb: list[dict] = []
        self.load()

    # ---- persistence -------------------------------------------------
    def load(self):
        with self.lock:
            self.runbook = yaml.safe_load(settings.runbook_path.read_text()) or []
            self.kb = yaml.safe_load(settings.kb_path.read_text()) or []
            self.reindex()

    def _save_runbook(self):
        settings.runbook_path.write_text(yaml.safe_dump(self.runbook, sort_keys=False, allow_unicode=True))

    # ---- index -------------------------------------------------------
    def reindex(self):
        with self.lock:
            docs = []
            for r in self.runbook:
                text = " ".join([r["title"], r["symptoms"], r.get("diagnosis", ""), r["fix"]])
                docs.append(Doc(r["id"], "runbook", r["title"], text, r))
            for k in self.kb:
                text = " ".join([k["title"], k["symptoms"], k.get("root_cause", ""), k.get("resolution", "")])
                docs.append(Doc(k["id"], "incident", k["title"], text, k))
            self.docs = docs
            self._tf = [Counter(tokenize(d.text)) for d in docs]
            self._df = Counter()
            for tf in self._tf:
                self._df.update(tf.keys())
            self._avg = (sum(sum(tf.values()) for tf in self._tf) / max(1, len(docs))) or 1.0

    def _idf(self, t: str) -> float:
        n = len(self.docs)
        df = self._df.get(t, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 3, kind: str | None = None) -> list[dict]:
        """Returns hits with raw BM25 `bm25` and `score` = query-idf coverage-normalised (0..1)."""
        with self.lock:
            q = tokenize(query)
            qset = set(q)
            denom = sum(self._idf(t) for t in qset) or 1.0
            res = []
            for d, tf in zip(self.docs, self._tf):
                if kind and d.kind != kind:
                    continue
                dl = sum(tf.values())
                s = 0.0
                matched = 0.0
                for t in qset:
                    f = tf.get(t, 0)
                    if not f:
                        continue
                    idf = self._idf(t)
                    matched += idf
                    s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / self._avg))
                if s > 0:
                    res.append({"id": d.id, "kind": d.kind, "title": d.title, "bm25": round(s, 3),
                                "score": round(matched / denom, 3), "doc": d.meta})
            res.sort(key=lambda h: h["bm25"], reverse=True)
            return res[:k]

    # ---- mutations ---------------------------------------------------
    def add_runbook_entry(self, title: str, symptoms: str, fix: str, action: str | None = None,
                          diagnosis: str = "", owner: str = "sre-oncall", source: str = "human") -> dict:
        with self.lock:
            nums = [int(m.group(1)) for r in self.runbook if (m := re.match(r"RB-(\d+)", r["id"]))]
            entry = {"id": f"RB-{(max(nums) if nums else 0) + 1:03d}", "title": title, "symptoms": symptoms,
                     "diagnosis": diagnosis, "fix": fix, "action": action or None, "owner": owner,
                     "source": source}
            self.runbook.append(entry)
            self._save_runbook()
            self.reindex()
            return entry

    def add_incident_report(self, report: dict):
        with self.lock:
            self.kb = [k for k in self.kb if k["id"] != report["id"]]
            self.kb.append(report)
            self.reindex()  # in-memory only; seed file untouched

    def get(self, doc_id: str) -> dict | None:
        for d in self.docs:
            if d.id == doc_id:
                return d.meta
        return None


store = RagStore.__new__(RagStore)  # created lazily in main (files must exist first)

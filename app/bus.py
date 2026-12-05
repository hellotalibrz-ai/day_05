"""Event bus: SQLite audit log (events, handoffs, incidents) + fan-out to SSE subscribers."""
import asyncio
import json
import sqlite3
import threading
from collections import deque

from .config import settings
from .models import Event, Handoff, Incident


class Bus:
    def __init__(self):
        settings.db_path.parent.mkdir(exist_ok=True)
        if settings.db_path.exists():
            settings.db_path.unlink()   # fresh run each start; the DB is the audit log of this session
        self.db = sqlite3.connect(settings.db_path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript("""
            CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, incident_id TEXT, agent TEXT, type TEXT, message TEXT, data TEXT);
            CREATE TABLE handoffs(id TEXT PRIMARY KEY, incident_id TEXT, ts REAL, body TEXT);
            CREATE TABLE incidents(id TEXT PRIMARY KEY, body TEXT);""")
        self.subs: set[asyncio.Queue] = set()
        self.recent: deque = deque(maxlen=500)

    def publish(self, agent: str, type_: str, message: str, incident_id: str | None = None, **data) -> Event:
        ev = Event(agent=agent, type=type_, message=message, incident_id=incident_id, data=data)
        with self.lock:
            cur = self.db.execute("INSERT INTO events(ts,incident_id,agent,type,message,data) VALUES(?,?,?,?,?,?)",
                                  (ev.ts, incident_id, agent, type_, message, json.dumps(data, default=str)))
            ev.id = cur.lastrowid
            self.db.commit()
        self.recent.append(ev)
        self.broadcast("event", ev.model_dump())
        return ev

    def broadcast(self, kind: str, payload: dict):
        for q in list(self.subs):
            try:
                q.put_nowait((kind, payload))
            except asyncio.QueueFull:
                pass

    def save_handoff(self, h: Handoff):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO handoffs VALUES(?,?,?,?)",
                            (h.id, h.incident_id, h.timestamp, h.model_dump_json()))
            self.db.commit()

    def save_incident(self, inc: Incident):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO incidents VALUES(?,?)", (inc.id, inc.model_dump_json()))
            self.db.commit()
        self.broadcast("incident", inc.model_dump())

    def subscribe(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=1000)
        self.subs.add(q)
        return q

    def unsubscribe(self, q):
        self.subs.discard(q)

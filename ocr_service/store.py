"""Usage counters (SQLite) and the short-lived result cache (memory only)."""
import os
import sqlite3
import threading
import time
from collections import OrderedDict


class Usage:
    COLUMNS = ("extract", "ocr", "render", "errors")

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(os.path.join(folder, "usage.sqlite3"), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS usage (name TEXT, day TEXT, kind TEXT, n INTEGER, PRIMARY KEY (name, day, kind))")
        self.db.commit()

    def add(self, name, *kinds):
        day = time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock, self.db:
            self.db.executemany("INSERT INTO usage VALUES (?, ?, ?, 1) ON CONFLICT DO UPDATE SET n = n + 1",
                                [(name, day, k) for k in kinds])

    def report(self, names, start, end):
        with self.lock:
            rows = self.db.execute("SELECT name, day, kind, n FROM usage WHERE day BETWEEN ? AND ? ORDER BY day", (start, end)).fetchall()
        out = {n: OrderedDict() for n in names}
        for name, day, kind, n in rows:
            if name in out:
                out[name].setdefault(day, dict.fromkeys(self.COLUMNS, 0))[kind] = n
        return [{"name": n, "days": [{"date": d, **v} for d, v in days.items()]} for n, days in out.items()]

    def close(self):
        with self.lock:
            self.db.close()


class Cache:
    """Results only, never images. Lost on restart."""

    def __init__(self, ttl, max_items=200):
        self.ttl, self.max_items = ttl, max_items
        self.items = OrderedDict()

    def get(self, key):
        hit = self.items.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        self.items.pop(key, None)

    def put(self, key, value):
        now = time.monotonic()
        for k in [k for k, (t, _) in self.items.items() if t <= now]:
            del self.items[k]
        if self.ttl:
            self.items[key] = (now + self.ttl, value)
        while len(self.items) > self.max_items:
            self.items.popitem(last=False)

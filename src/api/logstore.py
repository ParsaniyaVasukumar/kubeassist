"""SQLite request log: latency, tokens, estimated cost, guardrail events. Stores only redacted questions."""
import json
import sqlite3
import threading
import time
from pathlib import Path

COLUMNS = ["id", "ts", "question", "intent", "status", "blocked_reason", "cached", "latency_ms", "route_ms",
           "retrieve_ms", "generate_ms", "llm_calls", "prompt_tokens", "completion_tokens", "est_cost_usd",
           "usage_estimated", "redacted", "stream"]


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(p * len(values)))], 1)


class LogStore:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, ts REAL, question TEXT, intent TEXT, status TEXT, "
            "blocked_reason TEXT, cached INTEGER, latency_ms REAL, route_ms REAL, retrieve_ms REAL, generate_ms REAL, "
            "llm_calls INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, est_cost_usd REAL, "
            "usage_estimated INTEGER, redacted TEXT, stream INTEGER)")
        self.db.commit()

    def log(self, **row):
        row = {"ts": time.time(), "cached": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
               "est_cost_usd": 0.0, "usage_estimated": 0, "stream": 0, **row}
        row["redacted"] = json.dumps(row.get("redacted") or {})
        values = [row.get(c) for c in COLUMNS]
        with self.lock:
            self.db.execute(f"INSERT OR REPLACE INTO requests ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})", values)
            self.db.commit()

    def stats(self, limit: int = 1000) -> dict:
        with self.lock:
            rows = self.db.execute(
                "SELECT status, blocked_reason, cached, latency_ms, route_ms, retrieve_ms, generate_ms, llm_calls, "
                "prompt_tokens, completion_tokens, est_cost_usd, redacted FROM requests ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        ok = [r for r in rows if r[0] == "ok"]
        lat = [r[3] for r in ok if r[3] is not None and not r[2]]   # exclude cache hits from latency figures
        avg = lambda i: round(sum((r[i] or 0) for r in ok) / len(ok), 1) if ok else None
        return {
            "requests": len(rows), "ok": len(ok), "errors": sum(r[0] == "error" for r in rows),
            "blocked": sum(r[0] == "blocked" for r in rows), "cache_hits": sum(bool(r[2]) for r in rows),
            "requests_with_redactions": sum(1 for r in rows if r[11] and r[11] != "{}"),
            "latency_ms": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
            "avg_stage_ms": {"route": avg(4), "retrieve": avg(5), "generate": avg(6)},
            "tokens": {"prompt": sum(r[8] or 0 for r in rows), "completion": sum(r[9] or 0 for r in rows)},
            "est_cost_usd": round(sum(r[10] or 0 for r in rows), 5),
            "window": f"last {len(rows)} requests",
        }

"""Small TTL + LRU cache for answers. Keys are built from already-redacted text, so no secrets are stored."""
import hashlib
import json
import time
from collections import OrderedDict


def make_key(question: str, history: list[dict], k: int) -> str:
    q = " ".join(question.lower().split())
    return hashlib.sha256(json.dumps([q, history, k], ensure_ascii=False).encode()).hexdigest()


class TTLCache:
    def __init__(self, max_items: int = 256, ttl_s: float = 3600):
        self.max, self.ttl = max_items, ttl_s
        self.data: OrderedDict = OrderedDict()

    def get(self, key: str, now: float | None = None):
        now = time.monotonic() if now is None else now
        item = self.data.get(key)
        if not item:
            return None
        if now - item[0] > self.ttl:
            del self.data[key]
            return None
        self.data.move_to_end(key)
        return item[1]

    def set(self, key: str, value, now: float | None = None):
        self.data[key] = (time.monotonic() if now is None else now, value)
        self.data.move_to_end(key)
        while len(self.data) > self.max:
            self.data.popitem(last=False)

"""Sliding-window rate limiter (in memory, per process). Protects the free-tier LLM quota on a public demo."""
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, max_requests: int, window_s: float = 60.0):
        self.max, self.window = max_requests, window_s
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Returns (allowed, seconds_until_retry)."""
        now = time.monotonic() if now is None else now
        q = self.hits[key]
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.max:
            return False, round(self.window - (now - q[0]), 1)
        q.append(now)
        return True, 0.0

from src.api.cache import TTLCache, make_key
from src.api.logstore import LogStore
from src.api.ratelimit import RateLimiter
from src.usage import Usage, estimate_tokens


def test_rate_limiter_window_slides():
    rl = RateLimiter(2, window_s=10)
    assert rl.allow("a", now=0)[0] and rl.allow("a", now=1)[0]
    ok, retry = rl.allow("a", now=2)
    assert not ok and retry == 8.0
    assert rl.allow("a", now=10.5)[0]          # the first hit has expired
    assert rl.allow("b", now=2)[0]             # other clients are unaffected


def test_cache_ttl_and_lru_eviction():
    c = TTLCache(max_items=2, ttl_s=10)
    c.set("a", 1, now=0)
    c.set("b", 2, now=0)
    assert c.get("a", now=1) == 1               # touching 'a' makes 'b' the oldest
    c.set("c", 3, now=1)
    assert c.get("b", now=1) is None and c.get("a", now=2) == 1 and c.get("c", now=2) == 3
    assert c.get("a", now=20) is None           # expired


def test_cache_key_ignores_case_and_spacing_but_not_history_or_k():
    assert make_key("What is  a Pod?", [], 5) == make_key("what is a pod?", [], 5)
    assert make_key("q", [], 5) != make_key("q", [], 3)
    assert make_key("q", [], 5) != make_key("q", [{"role": "user", "content": "x"}], 5)


def test_usage_cost_and_estimates():
    u = Usage()
    u.add(1_000_000, 1_000_000)
    assert u.llm_calls == 1 and abs(u.cost_usd() - (0.17 + 0.36)) < 1e-9 and not u.estimated
    u.add(10, 10, estimated=True)
    assert u.estimated and u.as_dict()["llm_calls"] == 2
    assert estimate_tokens("abcd" * 10) == 10


def test_logstore_percentiles_and_exclusions():
    s = LogStore(":memory:")
    for i, ms in enumerate([100, 200, 300, 400]):
        s.log(id=f"r{i}", question="q", status="ok", latency_ms=ms, route_ms=10, retrieve_ms=20, generate_ms=30)
    s.log(id="c", question="q", status="ok", latency_ms=1, cached=1)        # cache hit: excluded from latency
    s.log(id="e", question="q", status="error", latency_ms=50)
    st = s.stats()
    assert st["requests"] == 6 and st["errors"] == 1 and st["cache_hits"] == 1
    assert st["latency_ms"]["p50"] == 300 and st["latency_ms"]["p95"] == 400

from app.ratelimit import RateLimiter


def test_burst_then_refill():
    now = [0.0]
    limiter = RateLimiter(per_minute=60, burst=2, clock=lambda: now[0])
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") == 1.0
    now[0] = 1.0
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") > 0


def test_keys_are_independent():
    limiter = RateLimiter(per_minute=1, burst=1, clock=lambda: 0.0)
    assert limiter.acquire("a") == 0
    assert limiter.acquire("a") > 0
    assert limiter.acquire("b") == 0


def test_idle_time_never_exceeds_burst():
    now = [0.0]
    limiter = RateLimiter(per_minute=60, burst=2, clock=lambda: now[0])
    limiter.acquire("a")
    now[0] = 3600.0
    assert [limiter.acquire("a") == 0 for _ in range(3)] == [True, True, False]

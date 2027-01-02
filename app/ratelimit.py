import math
import time
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from app.auth import require_api_key


class RateLimiter:
    def __init__(self, per_minute: int, burst: int, clock=time.monotonic) -> None:
        self.refill_per_second = per_minute / 60
        self.burst = burst
        self.clock = clock
        self.buckets: dict[str, tuple[float, float]] = {}

    def acquire(self, key: str) -> float:
        now = self.clock()
        tokens, updated = self.buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - updated) * self.refill_per_second)
        if tokens >= 1:
            self.buckets[key] = (tokens - 1, now)
            return 0.0
        self.buckets[key] = (tokens, now)
        return (1 - tokens) / self.refill_per_second


async def enforce_rate_limit(
    request: Request,
    api_key: Annotated[str, Depends(require_api_key)],
) -> None:
    wait = request.app.state.limiter.acquire(api_key)
    if wait > 0:
        headers = {"Retry-After": str(math.ceil(wait))}
        raise HTTPException(status_code=429, detail="Rate limit exceeded", headers=headers)

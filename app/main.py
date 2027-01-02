import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request

from app.cache import ExactCache, make_key
from app.config import cost_usd, get_settings
from app.providers.base import ProviderError
from app.ratelimit import RateLimiter, enforce_rate_limit
from app.router import build_router
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.cache = ExactCache(settings.cache_ttl_seconds, settings.cache_max_entries)
    app.state.limiter = RateLimiter(
        settings.rate_limit_per_minute, settings.rate_limit_burst
    )
    async with httpx.AsyncClient(timeout=settings.provider_timeout_seconds) as client:
        app.state.router = build_router(client, settings)
        yield


app = FastAPI(title="LLM Gateway", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat", dependencies=[Depends(enforce_rate_limit)])
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    route = request.app.state.router.route(body)
    cache = request.app.state.cache
    key = make_key(route.provider.model, body.prompt, body.max_tokens, body.temperature)
    use_cache = body.temperature == 0
    started = time.perf_counter()
    result = cache.get(key) if use_cache else None
    cached = result is not None

    if result is None:
        try:
            result = await route.provider.generate(
                body.prompt, body.max_tokens, body.temperature
            )
        except ProviderError as error:
            logger.warning("provider failed: %s", error)
            raise HTTPException(
                status_code=502, detail="Model provider failed"
            ) from error
        if use_cache:
            cache.set(key, result)
    latency_ms = (time.perf_counter() - started) * 1000
    cost = (
        0.0
        if cached
        else cost_usd(
            result.model, result.usage.input_tokens, result.usage.output_tokens
        )
    )
    return ChatResponse(
        **result.model_dump(),
        tier=route.tier,
        cost_usd=cost,
        latency_ms=latency_ms,
        cached=cached,
    )

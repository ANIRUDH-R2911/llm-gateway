import pytest
from fastapi.testclient import TestClient

from app import main
from app.cache import ExactCache
from app.config import Settings, get_settings
from app.providers.base import ProviderError
from app.ratelimit import RateLimiter
from app.router import Router
from app.schemas import ProviderResult, Usage

SETTINGS = Settings(
    env_file=None,
    groq_api_key="test",
    gemini_api_key="test",
    gateway_api_keys="key-one, key-two",
)


class FakeProvider:
    model = "openai/gpt-oss-20b"

    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    async def generate(self, prompt, max_tokens, temperature):
        self.calls += 1
        if self.error:
            raise self.error
        usage = Usage(input_tokens=1_000_000, output_tokens=0)
        return ProviderResult(
            text="hi", provider="fake", model="openai/gpt-oss-20b", usage=usage
        )


@pytest.fixture
def provider():
    fake = FakeProvider()
    main.app.dependency_overrides[get_settings] = lambda: SETTINGS
    main.app.state.router = Router(cheap=fake, strong=fake)
    main.app.state.cache = ExactCache(ttl_seconds=60, max_entries=10)
    main.app.state.limiter = RateLimiter(per_minute=60, burst=100)
    yield fake
    main.app.dependency_overrides.clear()


client = TestClient(main.app)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_rejects_bad_key(provider, headers):
    response = client.post("/v1/chat", json={"prompt": "hello"}, headers=headers)
    assert response.status_code == 401
    assert provider.calls == 0


@pytest.mark.parametrize("key", ["key-one", "key-two"])
def test_chat_success(provider, key):
    response = client.post(
        "/v1/chat", json={"prompt": "hello"}, headers={"X-API-Key": key}
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["text"], body["tier"]) == ("hi", "cheap")
    assert body["cost_usd"] == pytest.approx(0.17)


def test_provider_failure_returns_502(provider):
    provider.error = ProviderError("secret detail", retryable=True)
    response = client.post(
        "/v1/chat", json={"prompt": "hello"}, headers={"X-API-Key": "key-one"}
    )
    assert response.status_code == 502
    assert "secret detail" not in response.text


def test_lifespan_builds_router(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: SETTINGS)
    with TestClient(main.app) as live:
        assert live.get("/health").status_code == 200
        assert main.app.state.router.providers["strong"].model == "openai/gpt-oss-120b"


def post(**extra):
    return client.post(
        "/v1/chat", json={"prompt": "hello", **extra}, headers={"X-API-Key": "key-one"}
    )


def test_repeat_request_is_cached(provider):
    first, second = post().json(), post().json()
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["cost_usd"] == 0
    assert provider.calls == 1


def test_nonzero_temperature_skips_cache(provider):
    post(temperature=0.7)
    assert post(temperature=0.7).json()["cached"] is False
    assert provider.calls == 2


def test_failures_are_not_cached(provider):
    provider.error = ProviderError("down", retryable=True)
    assert post().status_code == 502
    provider.error = None
    assert post().json()["cached"] is False


def test_rate_limit_returns_429(provider):
    main.app.state.limiter = RateLimiter(per_minute=1, burst=1)
    assert post().status_code == 200
    response = post()
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0

import pytest

from app.config import Settings
from app.router import Router, build_router
from app.schemas import ChatRequest

CHEAP = object()
STRONG = object()


@pytest.mark.parametrize(
    ("prompt", "force_tier", "tier", "reasons"),
    [
        ("What is the capital of India?", None, "cheap", ()),
        ("Prove that 2 is prime.", None, "strong", ("reasoning",)),
        ("Prove that 2 is prime.", "cheap", "cheap", ("forced",)),
        ("What is the capital of India?", "strong", "strong", ("forced",)),
    ],
)
def test_route(prompt, force_tier, tier, reasons):
    router = Router(cheap=CHEAP, strong=STRONG)
    route = router.route(ChatRequest(prompt=prompt, force_tier=force_tier))
    assert route.tier == tier
    assert route.provider is (CHEAP if tier == "cheap" else STRONG)
    assert route.reasons == reasons


def test_build_router_uses_configured_models():
    settings = Settings(
        _env_file=None,
        groq_api_key="test",
        gemini_api_key="test",
        gateway_api_keys="test",
        cheap_model="small",
        strong_model="big",
    )
    router = build_router(client=object(), settings=settings)
    assert router.providers["cheap"].model == "small"
    assert router.providers["strong"].model == "big"

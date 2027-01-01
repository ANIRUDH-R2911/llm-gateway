from app.cache import ExactCache, make_key
from app.schemas import ProviderResult, Usage

RESULT = ProviderResult(
    text="hi", provider="fake", model="m", usage=Usage(input_tokens=1, output_tokens=1)
)


def test_key_depends_on_every_part():
    base = ("m", "p", 10, 0.0)
    others = [
        ("x", "p", 10, 0.0),
        ("m", "P", 10, 0.0),
        ("m", "p", 11, 0.0),
        ("m", "p", 10, 0.5),
    ]
    assert make_key(*base) == make_key(*base)
    assert all(make_key(*other) != make_key(*base) for other in others)


def test_entry_expires():
    now = [0.0]
    cache = ExactCache(ttl_seconds=10, max_entries=5, clock=lambda: now[0])
    cache.set("a", RESULT)
    now[0] = 9.9
    assert cache.get("a") == RESULT
    now[0] = 10.0
    assert cache.get("a") is None


def test_evicts_least_recently_used():
    cache = ExactCache(ttl_seconds=60, max_entries=2)
    cache.set("a", RESULT)
    cache.set("b", RESULT)
    cache.get("a")
    cache.set("c", RESULT)
    assert cache.get("b") is None
    assert cache.get("a") == RESULT
    assert cache.get("c") == RESULT

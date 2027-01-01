import hashlib
import json
import time
from collections import OrderedDict

from app.schemas import ProviderResult


def make_key(model: str, prompt: str, max_tokens: int, temperature: float) -> str:
    raw = json.dumps([model, prompt, max_tokens, temperature])
    return hashlib.sha256(raw.encode()).hexdigest()


class ExactCache:
    def __init__(
        self, ttl_seconds: float, max_entries: int, clock=time.monotonic
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.clock = clock
        self.entries: OrderedDict[str, tuple[float, ProviderResult]] = OrderedDict()

    def get(self, key: str) -> ProviderResult | None:
        entry = self.entries.get(key)
        if entry is None:
            return None
        expires_at, result = entry
        if self.clock() >= expires_at:
            del self.entries[key]
            return None
        self.entries.move_to_end(key)
        return result

    def set(self, key: str, result: ProviderResult) -> None:
        self.entries[key] = (self.clock() + self.ttl_seconds, result)
        self.entries.move_to_end(key)
        if len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)

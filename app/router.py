from dataclasses import dataclass

import httpx

from app.config import Settings
from app.providers.base import Provider
from app.providers.groq import GroqProvider
from app.schemas import ChatRequest, Tier
from app.scorer import score_prompt


@dataclass(frozen=True)
class Route:
    tier: Tier
    provider: Provider
    reasons: tuple[str, ...]


class Router:
    def __init__(self, cheap: Provider, strong: Provider) -> None:
        self.providers: dict[Tier, Provider] = {"cheap": cheap, "strong": strong}

    def route(self, request: ChatRequest) -> Route:
        if request.force_tier is not None:
            tier, reasons = request.force_tier, ("forced",)
        else:
            score = score_prompt(request.prompt)
            tier, reasons = score.tier, score.reasons
        return Route(tier=tier, provider=self.providers[tier], reasons=reasons)


def build_router(client: httpx.AsyncClient, settings: Settings) -> Router:
    api_key = settings.groq_api_key.get_secret_value()
    return Router(
        cheap=GroqProvider(client, api_key, settings.cheap_model),
        strong=GroqProvider(client, api_key, settings.strong_model),
    )

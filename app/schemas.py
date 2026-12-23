from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Tier = Literal["cheap", "strong"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=1024, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    force_tier: Tier | None = None


class Usage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class ProviderResult(BaseModel):
    text: str
    provider: str
    model: str
    usage: Usage


class ChatResponse(ProviderResult):
    tier: Tier
    cost_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cached: bool = False
    fallback_used: bool = False

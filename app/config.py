from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PRICES = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: SecretStr
    gemini_api_key: SecretStr
    gateway_api_keys: SecretStr

    cheap_model: str = "openai/gpt-oss-20b"
    strong_model: str = "openai/gpt-oss-120b"
    fallback_model: str = "gemini-3.5-flash-lite"
    provider_timeout_seconds: float = 30.0
    cache_ttl_seconds: float = 3600.0
    cache_max_entries: int = 1000
    rate_limit_per_minute: int = 20
    rate_limit_burst: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000

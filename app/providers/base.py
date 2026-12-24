from abc import ABC, abstractmethod

import httpx

from app.schemas import ProviderResult

RETRYABLE_STATUS = {
    408,
    429,
    500,
    502,
    503,
    504,
}


class ProviderError(Exception):
    "the single error type the rest of the gateway has to handle"

    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(ABC):
    name: str

    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str) -> None:
        self.client = client
        self.api_key = api_key
        self.model = model

    @abstractmethod
    async def generate(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> ProviderResult: ...

    async def _post(self, url: str, headers: dict, body: dict) -> dict:
        try:
            response = await self.client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as error:
            raise ProviderError(f"{self.name}: timed out", retryable=True) from error
        except httpx.TransportError as error:
            raise ProviderError(
                f"{self.name}: network error", retryable=True
            ) from error

        if response.status_code != 200:
            retryable = response.status_code in RETRYABLE_STATUS
            raise ProviderError(f"{self.name}: HTTP {response.status_code}", retryable)

        try:
            return response.json()
        except ValueError as error:
            raise ProviderError(f"{self.name}: invalid JSON", retryable=True) from error

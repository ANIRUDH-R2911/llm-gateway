from app.providers.base import Provider, ProviderError
from app.schemas import ProviderResult, Usage

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


class GeminiProvider(Provider):
    name = "gemini"

    async def generate(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> ProviderResult:
        headers = {"x-goog-api-key": self.api_key}
        body = {
            "model": self.model,
            "input": prompt,
            "store": False,
            "generation_config": {
                "max_output_tokens": max_tokens,
                "thinking_level": "high",
            },
        }
        data = await self._post(GEMINI_URL, headers, body)
        try:
            text = "".join(
                part["text"]
                for step in data["steps"]
                if step["type"] == "model_output"
                for part in step["content"]
                if part["type"] == "text"
            )
            counts = data["usage"]
            usage = Usage(
                input_tokens=counts["total_input_tokens"],
                output_tokens=counts["total_output_tokens"]
                + counts.get("total_thought_tokens", 0),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ProviderError(
                "gemini: unexpected reply shape", retryable=False
            ) from error

        if not text:
            raise ProviderError("gemini: empty answer", retryable=False)

        return ProviderResult(
            text=text, provider=self.name, model=self.model, usage=usage
        )

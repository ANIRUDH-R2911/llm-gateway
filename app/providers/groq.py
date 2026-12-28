from app.providers.base import Provider, ProviderError
from app.schemas import ProviderResult, Usage

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions" 


class GroqProvider(Provider): 
    name = "groq"
    reasoning_effort = "low" 

    async def generate(self, prompt: str, max_tokens: int, temperature: float) -> ProviderResult:
        headers = {
            "Authorization": f"Bearer {self.api_key}"
        } 
        body = { 
            "model": self.model, 
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": max_tokens,  
            "temperature": temperature,  
            "reasoning_effort": self.reasoning_effort,
            "include_reasoning": False, 
        }  
        data = await self._post(GROQ_URL, headers, body)  

        try:  
            text = data["choices"][0]["message"]["content"]  
            usage = Usage( 
                input_tokens=data["usage"]["prompt_tokens"], 
                output_tokens=data["usage"]["completion_tokens"], 
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError("groq: unexpected reply shape", retryable=False) from error
        if not text:
            raise ProviderError("groq: empty answer", retryable=False)

        return ProviderResult(text=text, provider=self.name, model=self.model, usage=usage)

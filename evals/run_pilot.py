import asyncio
import json
import re
import time
from pathlib import Path

import httpx

from app.config import cost_usd, get_settings
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider

QUESTIONS = Path("evals/pilot_questions.jsonl")
RESULTS = Path("evals/results/pilot_results.jsonl") 
PAUSE_SECONDS = 7 
RETRY_WAIT_SECONDS = 30
ATTEMPTS = 3


def is_correct(text: str, answer: str, check: str) -> bool: 
    clean = text.replace("*", "").strip().rstrip(".").lower()
    if check == "exact":
        return clean == answer.lower()
    numbers = re.findall(r"-?\d+(?:\.\d+)?", clean.replace(",", ""))
    return len(numbers) == 1 and float(numbers[0]) == float(answer)


async def ask(provider, question: dict) -> dict | None:
    for attempt in range(1, ATTEMPTS + 1):
        start = time.perf_counter()
        try:
            result = await provider.generate(question["prompt"], 1024, 0.0)
        except ProviderError as error:
            print(f"{question['id']} attempt {attempt}: {error}")
            if not error.retryable or attempt == ATTEMPTS:
                return None
            await asyncio.sleep(RETRY_WAIT_SECONDS)
            continue
        usage = result.usage
        return {
            "id": question["id"],
            "difficulty": question["difficulty"], 
            "provider": provider.name,
            "model": result.model,
            "text": result.text,
            "correct": is_correct(result.text, question["answer"], question["check"]),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": cost_usd(result.model, usage.input_tokens, usage.output_tokens),
            "latency_s": round(time.perf_counter() - start, 3),
        }


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save(rows: list[dict | None]) -> None: 
    with RESULTS.open("a", encoding="utf-8") as file:
        for row in filter(None, rows):
            file.write(json.dumps(row) + "\n")


def summarise(rows: list[dict], total: int) -> None:
    for name in ("groq", "gemini"):
        mine = [r for r in rows if r["provider"] == name]
        if not mine:
            print(f"{name}: no answers")
            continue
        for level in ("easy", "hard"): 
            group = [r for r in mine if r["difficulty"] == level]
            print(f"{name} {level}: {sum(r['correct'] for r in group)} correct of {len(group)} answered")
        cost = sum(r["cost_usd"] for r in mine) / len(mine)
        latency = sorted(r["latency_s"] for r in mine)[len(mine) // 2]
        print(f"{name}: {len(mine)}/{total} answered, ${cost:.8f} per request, median {latency}s")


async def main() -> None:
    settings = get_settings()
    questions = load(QUESTIONS)
    done = {(r["provider"], r["id"]) for r in load(RESULTS)}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=settings.provider_timeout_seconds) as client:
        providers = [
            GroqProvider(client, settings.groq_api_key.get_secret_value(), settings.cheap_model),
            GeminiProvider(client, settings.gemini_api_key.get_secret_value(), settings.strong_model),
        ]
        for question in questions:
            todo = [p for p in providers if (p.name, question["id"]) not in done]
            if not todo:
                continue
            rows = await asyncio.gather(*(ask(p, question) for p in todo))
            await asyncio.to_thread(save, rows)
            print(f"{question['id']} done")
            await asyncio.sleep(PAUSE_SECONDS)
    summarise(load(RESULTS), len(questions))


if __name__ == "__main__":
    asyncio.run(main())
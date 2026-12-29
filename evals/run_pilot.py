import argparse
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

SETUPS = {
    "groq-low": ("groq", "reasoning_effort", "low"),
    "groq-high": ("groq", "reasoning_effort", "high"),
    "groq-120b-low": ("groq", "reasoning_effort", "low"),
    "gemini-minimal": ("gemini", "thinking_level", "minimal"),
    "gemini-high": ("gemini", "thinking_level", "high"),
}
GROQ_MODELS = {"groq-120b-low": "openai/gpt-oss-120b"}
MAX_TOKENS = 4096
PAUSE_SECONDS = 7
RETRY_WAIT_SECONDS = 30
ATTEMPTS = 3


def is_correct(text: str, answer: str, check: str) -> bool:
    clean = text.replace("*", "").strip().rstrip(".").lower()
    if check == "exact":
        return clean == answer.lower()
    numbers = re.findall(r"-?\d+(?:\.\d+)?", clean.replace(",", ""))
    return len(numbers) == 1 and float(numbers[0]) == float(answer)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


async def ask(provider, question: dict) -> dict | None:
    for attempt in range(1, ATTEMPTS + 1):
        start = time.perf_counter()
        try:
            result = await provider.generate(question["prompt"], MAX_TOKENS, 0.0)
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
            "model": result.model,
            "text": result.text,
            "correct": is_correct(result.text, question["answer"], question["check"]),
            "truncated": usage.output_tokens >= MAX_TOKENS * 0.95,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": cost_usd(result.model, usage.input_tokens, usage.output_tokens),
            "latency_s": round(time.perf_counter() - start, 3),
        }


def summarise(setup: str, rows: list[dict], total: int) -> None:
    if not rows:
        print(f"{setup}: no answers")
        return
    for level in sorted({r["difficulty"] for r in rows}):
        group = [r for r in rows if r["difficulty"] == level]
        print(f"{setup} {level}: {sum(r['correct'] for r in group)} correct of {len(group)} answered")
    cost = sum(r["cost_usd"] for r in rows) / len(rows)
    latency = sorted(r["latency_s"] for r in rows)[len(rows) // 2]
    cut = sum(r["truncated"] for r in rows)
    print(f"{setup}: {len(rows)}/{total} answered, {cut} truncated, ${cost:.8f} per request, median {latency}s")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("setup", choices=SETUPS)
    parser.add_argument("questions", nargs="?", default="evals/pilot_questions.jsonl")
    args = parser.parse_args()
    name, attribute, level = SETUPS[args.setup]
    questions = load(Path(args.questions))
    if not questions:
        parser.error(f"no questions found in {args.questions}")
    results = Path("evals/results") / f"{Path(args.questions).stem}__{args.setup}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True) 
    done = {r["id"] for r in load(results)}
    settings = get_settings()
    async with httpx.AsyncClient(timeout=settings.provider_timeout_seconds) as client:
        if name == "groq":
            model = GROQ_MODELS.get(args.setup, settings.cheap_model)
            provider = GroqProvider(client, settings.groq_api_key.get_secret_value(), model)
        else:
            provider = GeminiProvider(client, settings.gemini_api_key.get_secret_value(), settings.strong_model)
        setattr(provider, attribute, level)
        for question in questions:
            if question["id"] in done: 
                continue  
            row = await ask(provider, question) 
            if row:
                await asyncio.to_thread(save, results, row) 
            print(f"{question['id']} finished")
            await asyncio.sleep(PAUSE_SECONDS)
    summarise(args.setup, load(results), len(questions))


if __name__ == "__main__":
    asyncio.run(main())
import re
from dataclasses import dataclass

from app.schemas import Tier

STRONG_THRESHOLD = 2
LONG_PROMPT_CHARS = 600
VERY_LONG_PROMPT_CHARS = 2000

SIGNALS = (
    (
        "reasoning",
        2,
        re.compile(
            r"\b(prove|derive|analy[sz]e|compare|trade-?offs?|design|debug|optimi[sz]e|explain why|step[- ]by[- ]step)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "math",
        2,
        re.compile(
            r"\b(probability|remainder|how many ways|permutations?|integral|derivative|equation)\b|\d\s*[*^]\s*\d",
            re.IGNORECASE,
        ),
    ),
    ("code", 1, re.compile(r"```|\bdef \w+\(|\bfunction \w+\(|\bTraceback\b")),
)


@dataclass(frozen=True)
class Score:
    points: int
    reasons: tuple[str, ...]
    tier: Tier


def score_prompt(prompt: str) -> Score:
    points = 0
    reasons: list[str] = []

    for name, weight, pattern in SIGNALS:
        if pattern.search(prompt):
            points += weight
            reasons.append(name)

    if len(prompt) >= VERY_LONG_PROMPT_CHARS:
        points += 2
        reasons.append("very_long")
    elif len(prompt) >= LONG_PROMPT_CHARS:
        points += 1
        reasons.append("long")

    tier: Tier = "strong" if points >= STRONG_THRESHOLD else "cheap"
    return Score(points=points, reasons=tuple(reasons), tier=tier)

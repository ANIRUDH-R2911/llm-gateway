import pytest

from app.scorer import LONG_PROMPT_CHARS, VERY_LONG_PROMPT_CHARS, score_prompt


@pytest.mark.parametrize(
    ("prompt", "tier", "reasons"),
    [
        ("What is the capital of India?", "cheap", ()),
        (
            "PROVE that the square root of 2 is irrational.",
            "strong",
            ("reasoning",),
        ),
        ("What is 4738 * 9264?", "strong", ("math",)),
        (
            "What does def add(a, b): return a + b do?",
            "cheap",
            ("code",),
        ),
        (
            "Debug this: def f(x): return x / 0",
            "strong",
            ("reasoning", "code"),
        ),
        (
            "Improve the sign for my designated seat.",
            "cheap",
            (),
        ),
    ],
)
def test_signals(prompt, tier, reasons):
    result = score_prompt(prompt)
    assert result.tier == tier
    assert result.reasons == reasons


@pytest.mark.parametrize(
    ("length", "points"),
    [
        (LONG_PROMPT_CHARS - 1, 0),
        (LONG_PROMPT_CHARS, 1),
        (VERY_LONG_PROMPT_CHARS - 1, 1),
        (VERY_LONG_PROMPT_CHARS, 2),
    ],
)
def test_length_boundaries(length, points):
    assert score_prompt("a" * length).points == points


def test_repeated_keyword_counts_once():
    assert score_prompt("compare compare compare").points == 2

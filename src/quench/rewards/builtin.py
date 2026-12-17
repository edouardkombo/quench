from __future__ import annotations

import importlib.util
import re
from collections.abc import Callable
from typing import Any

from quench.errors import RewardError
from quench.rewards.numbers import extract_answer, numbers_equal
from quench.rewards.text import completion_texts

RewardFn = Callable[..., list[float]]

_THINK_ANSWER = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.DOTALL)
_STEP_LINE = re.compile(
    r"^[ \t]*(?:step\s*\d+\b|\d+[.)][ \t]|[-*•][ \t])", re.IGNORECASE | re.MULTILINE
)


def _named(fn: RewardFn, name: str) -> RewardFn:
    fn.__name__ = name
    return fn


def _references(kwargs: dict[str, Any], column: str, expected: int) -> list[Any]:
    if column not in kwargs:
        raise RewardError(f"this reward needs a {column!r} column in the dataset")
    values = list(kwargs[column])
    if len(values) != expected:
        raise RewardError(f"{column!r} has {len(values)} rows for {expected} completions")
    return values


def answer_correctness(column: str = "answer", use_math_verify: bool = False) -> RewardFn:
    """1.0 for a numerically equal final answer, 0.0 otherwise. No partial credit."""
    verifier = _math_verifier() if use_math_verify else None

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        texts = completion_texts(completions)
        truths = _references(kwargs, column, len(texts))
        scores = []
        for text, truth in zip(texts, truths, strict=True):
            guess = extract_answer(text)
            if guess is None:
                scores.append(0.0)
            elif verifier is not None:
                scores.append(float(verifier(guess, str(truth))))
            else:
                scores.append(float(numbers_equal(guess, str(truth))))
        return scores

    return _named(reward, "answer_correctness")


def _math_verifier() -> Callable[[str, str], bool]:
    if importlib.util.find_spec("math_verify") is None:
        raise RewardError(
            "use_math_verify=true needs the 'math' extra: pip install 'math-verify>=0.5'"
        )
    from math_verify import parse, verify

    def check(guess: str, truth: str) -> bool:
        gold, answer = parse(truth), parse(guess)
        return bool(gold) and bool(answer) and bool(verify(gold, answer))

    return check


def reasoning_tags(open_tag: str = "reasoning", close_tag: str | None = None) -> RewardFn:
    """Fraction of the four reasoning/answer tags that appear exactly once."""
    tags = [f"<{open_tag}>", f"</{close_tag or open_tag}>", "<answer>", "</answer>"]

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [
            sum(text.count(tag) == 1 for tag in tags) / len(tags)
            for text in completion_texts(completions)
        ]

    return _named(reward, "reasoning_tags")


def think_answer_format() -> RewardFn:
    """1.0 only when the whole reply is ``<think>...</think><answer>...</answer>``."""

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [float(bool(_THINK_ANSWER.match(t))) for t in completion_texts(completions)]

    return _named(reward, "think_answer_format")


def response_structure(open_tag: str = "reasoning") -> RewardFn:
    block = re.compile(rf"<{open_tag}>.*?</{open_tag}>", re.DOTALL)
    answer = re.compile(r"<answer>.*?</answer>", re.DOTALL)

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [
            (bool(block.search(t)) + bool(answer.search(t))) / 2
            for t in completion_texts(completions)
        ]

    return _named(reward, "response_structure")


def step_format(min_steps: int = 3) -> RewardFn:
    if min_steps < 1:
        raise RewardError("min_steps must be at least 1")

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [
            min(1.0, len(_STEP_LINE.findall(t)) / min_steps) for t in completion_texts(completions)
        ]

    return _named(reward, "step_format")


def multiline(min_lines: int = 5) -> RewardFn:
    if min_lines < 1:
        raise RewardError("min_lines must be at least 1")

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [
            min(1.0, sum(1 for line in t.splitlines() if line.strip()) / min_lines)
            for t in completion_texts(completions)
        ]

    return _named(reward, "multiline")


def exact_match(column: str = "answer", case_sensitive: bool = False) -> RewardFn:
    """1.0 when the extracted answer (or the whole reply) equals the reference string."""

    def norm(s: str) -> str:
        s = " ".join(s.split())
        return s if case_sensitive else s.lower()

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        texts = completion_texts(completions)
        truths = _references(kwargs, column, len(texts))
        return [
            float(norm(extract_answer(t) or t) == norm(str(truth)))
            for t, truth in zip(texts, truths, strict=True)
        ]

    return _named(reward, "exact_match")


def length_cap(max_chars: int = 1500) -> RewardFn:
    """Linearly penalises replies longer than ``max_chars``; 0.0 up to the cap, down to -1.0."""
    if max_chars < 1:
        raise RewardError("max_chars must be at least 1")

    def reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [
            -min(1.0, max(0, len(t) - max_chars) / max_chars) for t in completion_texts(completions)
        ]

    return _named(reward, "length_cap")

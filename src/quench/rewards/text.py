from __future__ import annotations

from typing import Any

from quench.errors import RewardError


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            content = last.get("content")
            if isinstance(content, str):
                return content
    raise RewardError(f"cannot read a completion of type {type(completion).__name__}")


def completion_texts(completions: list[Any]) -> list[str]:
    return [completion_text(c) for c in completions]

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable
from typing import Any

from quench.config import RewardSpec
from quench.errors import RewardError
from quench.rewards import builtin
from quench.rewards.builtin import RewardFn

_FACTORIES: dict[str, Callable[..., RewardFn]] = {
    "answer_correctness": builtin.answer_correctness,
    "exact_match": builtin.exact_match,
    "reasoning_tags": builtin.reasoning_tags,
    "think_answer_format": builtin.think_answer_format,
    "response_structure": builtin.response_structure,
    "step_format": builtin.step_format,
    "multiline": builtin.multiline,
    "length_cap": builtin.length_cap,
}


def register(name: str) -> Callable[[Callable[..., RewardFn]], Callable[..., RewardFn]]:
    def wrap(factory: Callable[..., RewardFn]) -> Callable[..., RewardFn]:
        if name in _FACTORIES:
            raise RewardError(f"reward {name!r} is already registered")
        _FACTORIES[name] = factory
        return factory

    return wrap


def available() -> list[str]:
    return sorted(_FACTORIES)


def build(spec: RewardSpec) -> RewardFn:
    factory = _FACTORIES.get(spec.name)
    if factory is None:
        close = difflib.get_close_matches(spec.name, available(), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise RewardError(
            f"unknown reward {spec.name!r}.{hint} Available: {', '.join(available())}"
        )
    _check_params(spec.name, factory, spec.params)
    try:
        return factory(**spec.params)
    except TypeError as exc:
        raise RewardError(f"bad parameters for reward {spec.name!r}: {exc}") from exc


def build_all(specs: list[RewardSpec]) -> tuple[list[RewardFn], list[float]]:
    return [build(s) for s in specs], [s.weight for s in specs]


def _check_params(name: str, factory: Callable[..., Any], params: dict[str, Any]) -> None:
    accepted = set(inspect.signature(factory).parameters)
    unknown = sorted(set(params) - accepted)
    if unknown:
        raise RewardError(
            f"reward {name!r} has no parameter(s) {', '.join(unknown)}; accepted: "
            f"{', '.join(sorted(accepted)) or 'none'}"
        )

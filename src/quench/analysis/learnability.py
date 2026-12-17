from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quench.config import RewardSpec
from quench.errors import RewardError
from quench.rewards import build_all

Sampler = Callable[[list[list[dict[str, str]]], int], list[list[str]]]
CORRECTNESS_REWARDS = ("answer_correctness", "exact_match")


def flat_probability(p: float, group_size: int) -> float:
    """Chance that all ``group_size`` samples of a prompt earn the same binary outcome."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if group_size < 2:
        raise ValueError("group_size must be at least 2")
    return p**group_size + (1.0 - p) ** group_size


def groups_needed(p: float, target: float = 0.3, limit: int = 64) -> int | None:
    """Smallest group size whose flat probability is at most ``target``, if any."""
    for g in range(2, limit + 1):
        if flat_probability(p, g) <= target:
            return g
    return None


@dataclass(frozen=True, slots=True)
class Learnability:
    prompts: int
    group_size: int
    mean_reward: float
    pass_rate: float | None
    flat_share: float
    flat_floor: float | None
    solved: int
    hopeless: int
    learnable: int
    learnable_indices: tuple[int, ...]
    min_group_size: int | None

    @property
    def verdict(self) -> str:
        if self.flat_share >= 0.6:
            return "poor"
        if self.flat_share >= 0.3:
            return "fair"
        return "good"


def analyse(rewards: list[list[float]], correct: list[list[bool]] | None = None) -> Learnability:
    """Summarise a prompts x samples matrix of total rewards.

    A prompt is learnable when its samples do not all earn the same reward: only then does
    group-relative advantage give it a non-zero gradient.
    """
    if not rewards:
        raise ValueError("no prompts to analyse")
    k = len(rewards[0])
    if k < 2 or any(len(r) != k for r in rewards):
        raise ValueError("every prompt needs the same number of samples, at least 2")
    if correct is not None and (len(correct) != len(rewards) or any(len(c) != k for c in correct)):
        raise ValueError("correctness matrix does not match the reward matrix")

    flat = [len(set(row)) == 1 for row in rewards]
    learnable = tuple(i for i, is_flat in enumerate(flat) if not is_flat)
    solved = hopeless = 0
    pass_rate = None
    floor = None
    min_g = None
    if correct is not None:
        for is_flat, row in zip(flat, correct, strict=True):
            if is_flat and all(row):
                solved += 1
            elif is_flat and not any(row):
                hopeless += 1
        pass_rate = sum(sum(row) for row in correct) / (len(correct) * k)
        floor = flat_probability(pass_rate, k)
        min_g = groups_needed(pass_rate) if 0.0 < pass_rate < 1.0 else None
    return Learnability(
        prompts=len(rewards),
        group_size=k,
        mean_reward=sum(map(sum, rewards)) / (len(rewards) * k),
        pass_rate=pass_rate,
        flat_share=sum(flat) / len(flat),
        flat_floor=floor,
        solved=solved,
        hopeless=hopeless,
        learnable=len(learnable),
        learnable_indices=learnable,
        min_group_size=min_g,
    )


def score_samples(
    specs: list[RewardSpec],
    rows: list[dict[str, Any]],
    completions: list[list[str]],
) -> tuple[list[list[float]], list[list[bool]] | None]:
    """Apply the configured rewards to sampled completions, one prompt at a time."""
    if len(rows) != len(completions):
        raise RewardError("sampler returned a different number of prompts than it was given")
    fns, weights = build_all(specs)
    gate = next((i for i, fn in enumerate(fns) if fn.__name__ in CORRECTNESS_REWARDS), None)
    totals: list[list[float]] = []
    correct: list[list[bool]] | None = [] if gate is not None else None
    for row, texts in zip(rows, completions, strict=True):
        n = len(texts)
        columns = {key: [value] * n for key, value in row.items() if key != "prompt"}
        chat = [[{"role": "assistant", "content": t}] for t in texts]
        per_fn = [fn(prompts=[row["prompt"]] * n, completions=chat, **columns) for fn in fns]
        totals.append(
            [
                sum(w * scores[j] for w, scores in zip(weights, per_fn, strict=True))
                for j in range(n)
            ]
        )
        if correct is not None and gate is not None:
            correct.append([s >= 1.0 for s in per_fn[gate]])
    return totals, correct


def probe(
    specs: list[RewardSpec],
    rows: list[dict[str, Any]],
    sampler: Sampler,
    samples: int,
) -> Learnability:
    completions = sampler([r["prompt"] for r in rows], samples)
    totals, correct = score_samples(specs, rows, completions)
    return analyse(totals, correct)


def write_curriculum(rows: list[dict[str, Any]], indices: tuple[int, ...], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in indices:
            fh.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    return len(indices)


def render(result: Learnability) -> str:
    lines = [
        f"{result.prompts} prompts x {result.group_size} samples, mean reward {result.mean_reward:.3f}",
    ]
    if result.pass_rate is not None:
        lines.append(f"pass rate {result.pass_rate:.0%}")
    lines += [
        f"groups with zero learning signal: {result.flat_share:.0%}  ({result.verdict})",
        f"  already solved {result.solved}, hopeless {result.hopeless}, learnable {result.learnable}",
    ]
    if result.flat_floor is not None:
        lines.append(
            f"even if every prompt were equally hard, at least {result.flat_floor:.0%} "
            f"of groups of {result.group_size} would be flat at this pass rate"
        )
    if result.min_group_size and result.min_group_size > result.group_size:
        lines.append(f"to get under 30% flat you need group size >= {result.min_group_size}")
    if result.verdict != "good" and result.learnable:
        lines.append(
            f"training on the {result.learnable} learnable prompts only would waste "
            "no samples on flat groups: use --out to write them"
        )
    if result.learnable == 0:
        lines.append("no prompt has learning signal: change the task difficulty or the rewards")
    return "\n".join(lines)

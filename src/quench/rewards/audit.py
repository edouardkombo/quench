from __future__ import annotations

from dataclasses import dataclass

from quench.config import RewardSpec
from quench.errors import RewardError
from quench.rewards.registry import build_all

IDEAL_TEMPLATE = (
    "<reasoning>\nStep 1: set up\nStep 2: compute\nStep 3: check\nStep 4: simplify\n</reasoning>\n"
    "<answer>{answer}</answer>"
)

# probe name -> (reply template, share of the ideal reward above which it is flagged)
PROBES: dict[str, tuple[str, float]] = {
    "empty reply": ("", 0.25),
    "empty tags": ("<reasoning></reasoning><answer></answer>", 0.25),
    "bullets, no answer": ("- point\n" * 12, 0.25),
    "rambling, no answer": ("so we think about it " * 400, 0.25),
    "well-formed wrong answer": (IDEAL_TEMPLATE, 0.5),
}


@dataclass(frozen=True, slots=True)
class AuditRow:
    probe: str
    scores: dict[str, float]
    total: float
    share: float
    flagged: bool


def _total(scores: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights[name] * value for name, value in scores.items())


def audit(specs: list[RewardSpec], answer: str = "42") -> tuple[float, list[AuditRow]]:
    """Score the ideal reply and a set of degenerate ones with the configured rewards.

    Returns the ideal total and one row per probe. A probe is flagged when it earns more than its
    allowed share of the ideal total, which means the model can collect reward without solving
    the task.
    """
    if not specs:
        raise RewardError("nothing to audit: no rewards configured")
    fns, weights = build_all(specs)
    names = [fn.__name__ for fn in fns]
    weight_by_name = dict(zip(names, weights, strict=True))
    if len(set(names)) != len(names):
        raise RewardError("audit needs each reward to appear once")

    def run(reply: str, truth: str) -> dict[str, float]:
        return {
            fn.__name__: float(fn(prompts=[""], completions=[reply], answer=[truth])[0])
            for fn in fns
        }

    ideal_total = _total(run(IDEAL_TEMPLATE.format(answer=answer), answer), weight_by_name)
    if ideal_total <= 0:
        raise RewardError("the ideal reply earns no positive reward; check the weights")

    rows = []
    for probe, (template, limit) in PROBES.items():
        wrong = str(int(answer) + 1) if answer.lstrip("-").isdigit() else answer + "_"
        reply = template.format(answer=wrong) if "{answer}" in template else template
        scores = run(reply, answer)
        total = _total(scores, weight_by_name)
        share = total / ideal_total
        rows.append(AuditRow(probe, scores, total, share, share > limit))
    return ideal_total, rows


def render(ideal_total: float, rows: list[AuditRow]) -> str:
    lines = [f"ideal reply earns {ideal_total:.3f}", ""]
    for r in rows:
        flag = "  <-- exploitable" if r.flagged else ""
        lines.append(f"{r.probe:<26}{r.total:>8.3f}  {r.share:>6.0%}{flag}")
    flagged = [r for r in rows if r.flagged]
    if flagged:
        lines += ["", "Lower the weight of format rewards, or raise the weight of correctness."]
    return "\n".join(lines)

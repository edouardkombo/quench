import pytest

from quench.config import RewardSpec
from quench.errors import RewardError
from quench.rewards.audit import audit, render


def specs(**weights):
    return [RewardSpec(name=n, weight=w) for n, w in weights.items()]


def by_probe(rows):
    return {r.probe: r for r in rows}


def test_balanced_rewards_are_not_flagged():
    ideal, rows = audit(specs(answer_correctness=2.0, reasoning_tags=0.5, step_format=0.25))
    assert ideal == pytest.approx(2.75)
    assert not any(r.flagged for r in rows)
    assert by_probe(rows)["empty tags"].total == pytest.approx(0.5)


def test_format_heavy_rewards_are_flagged_as_exploitable():
    _, rows = audit(specs(answer_correctness=0.5, reasoning_tags=2.0, response_structure=2.0))
    flagged = {r.probe for r in rows if r.flagged}
    assert "empty tags" in flagged
    assert "well-formed wrong answer" in flagged


def test_wrong_answer_never_earns_correctness():
    _, rows = audit(specs(answer_correctness=1.0, reasoning_tags=1.0))
    assert by_probe(rows)["well-formed wrong answer"].scores["answer_correctness"] == 0.0


def test_non_numeric_reference_still_works():
    ideal, rows = audit(specs(exact_match=1.0, reasoning_tags=1.0), answer="Paris")
    assert ideal == pytest.approx(2.0)
    assert by_probe(rows)["well-formed wrong answer"].scores["exact_match"] == 0.0


def test_empty_and_zero_weight_configs_are_errors():
    with pytest.raises(RewardError):
        audit([])
    with pytest.raises(RewardError, match="no positive"):
        audit(specs(answer_correctness=0.0))


def test_render_mentions_the_fix_when_flagged():
    ideal, rows = audit(specs(answer_correctness=0.5, reasoning_tags=2.0, response_structure=2.0))
    text = render(ideal, rows)
    assert "exploitable" in text and "Lower the weight" in text

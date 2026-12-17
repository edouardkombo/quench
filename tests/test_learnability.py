import json

import pytest

from quench.analysis.learnability import (
    analyse,
    flat_probability,
    groups_needed,
    probe,
    render,
    score_samples,
    write_curriculum,
)
from quench.config import RewardSpec
from quench.errors import RewardError

SPECS = [RewardSpec("answer_correctness", 2.0), RewardSpec("reasoning_tags", 0.5)]


def test_flat_probability_closed_form():
    assert flat_probability(0.9, 8) == pytest.approx(0.9**8 + 0.1**8)
    assert flat_probability(0.5, 2) == pytest.approx(0.5)
    assert flat_probability(0.0, 4) == 1.0
    assert flat_probability(1.0, 4) == 1.0


def test_flat_probability_validates_input():
    with pytest.raises(ValueError):
        flat_probability(1.2, 4)
    with pytest.raises(ValueError):
        flat_probability(0.5, 1)


def test_larger_groups_are_never_flatter():
    values = [flat_probability(0.8, g) for g in range(2, 20)]
    assert values == sorted(values, reverse=True)


def test_groups_needed():
    assert groups_needed(0.5, target=0.3) == 3
    assert groups_needed(0.0) is None
    assert groups_needed(1.0) is None
    g = groups_needed(0.9)
    assert g is not None and flat_probability(0.9, g) <= 0.3 < flat_probability(0.9, g - 1)


def test_heterogeneity_can_only_increase_flat_share():
    """Jensen: the pooled formula is a floor for any spread of difficulties with the same mean."""
    per_prompt = [0.0, 0.1, 0.5, 0.9, 1.0, 0.7]
    pooled = sum(per_prompt) / len(per_prompt)
    mean_flat = sum(flat_probability(p, 8) for p in per_prompt) / len(per_prompt)
    assert mean_flat >= flat_probability(pooled, 8)


def test_analyse_classifies_prompts():
    rewards = [
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    correct = [[bool(x) for x in row] for row in rewards]
    r = analyse(rewards, correct)
    assert (r.solved, r.hopeless, r.learnable) == (1, 1, 2)
    assert r.learnable_indices == (2, 3)
    assert r.flat_share == 0.5
    assert r.pass_rate == pytest.approx(7 / 16)
    assert r.flat_floor == pytest.approx(flat_probability(7 / 16, 4))
    assert r.verdict == "fair"


def test_analyse_without_correctness_has_no_pass_rate():
    r = analyse([[1.0, 2.0], [1.0, 1.0]])
    assert r.pass_rate is None and r.flat_floor is None and r.learnable == 1


def test_analyse_rejects_bad_shapes():
    with pytest.raises(ValueError):
        analyse([])
    with pytest.raises(ValueError):
        analyse([[1.0]])
    with pytest.raises(ValueError):
        analyse([[1.0, 2.0], [1.0]])
    with pytest.raises(ValueError):
        analyse([[1.0, 2.0]], [[True]])


def test_verdict_thresholds():
    assert analyse([[1.0, 1.0]] * 7 + [[0.0, 1.0]] * 3).verdict == "poor"
    assert analyse([[1.0, 2.0]] * 9 + [[1.0, 1.0]]).verdict == "good"


def row(prompt, answer):
    return {"prompt": [{"role": "user", "content": prompt}], "answer": answer}


def test_score_samples_weights_and_correctness_gate():
    rows = [row("1+1", "2")]
    good = "<reasoning>x</reasoning><answer>2</answer>"
    bad = "<reasoning>x</reasoning><answer>3</answer>"
    totals, correct = score_samples(SPECS, rows, [[good, bad]])
    assert totals == [[pytest.approx(2.0 + 0.5), pytest.approx(0.5)]]
    assert correct == [[True, False]]


def test_score_samples_without_a_correctness_reward():
    totals, correct = score_samples([RewardSpec("reasoning_tags")], [row("q", "1")], [["a", "b"]])
    assert correct is None and totals == [[0.0, 0.0]]


def test_score_samples_checks_lengths():
    with pytest.raises(RewardError):
        score_samples(SPECS, [row("q", "1")], [])


def test_probe_end_to_end_with_a_fake_model():
    rows = [row("easy", "1"), row("hard", "2"), row("mixed", "3")]

    def sampler(prompts, k):
        outputs = {
            "easy": ["<answer>1</answer>"] * k,
            "hard": ["<answer>0</answer>"] * k,
            "mixed": ["<answer>3</answer>", "<answer>9</answer>"] * (k // 2),
        }
        return [outputs[p[-1]["content"]] for p in prompts]

    result = probe([RewardSpec("answer_correctness")], rows, sampler, 4)
    assert (result.solved, result.hopeless, result.learnable) == (1, 1, 1)
    assert result.learnable_indices == (2,)


def test_write_curriculum_round_trips(tmp_path):
    rows = [row("a", "1"), row("b", "2"), row("c", "3")]
    out = tmp_path / "sub" / "c.jsonl"
    assert write_curriculum(rows, (0, 2), out) == 2
    back = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert back == [rows[0], rows[2]]


def test_render_explains_the_waste_and_the_fix():
    rewards = [[1.0] * 8] * 9 + [[0.0, 1.0] * 4]
    text = render(analyse(rewards, [[bool(x) for x in r] for r in rewards]))
    assert "zero learning signal: 90%" in text and "poor" in text
    assert "--out" in text

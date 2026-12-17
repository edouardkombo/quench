from pathlib import Path

import pytest

from quench.config import from_dict, load_config, to_dict
from quench.errors import ConfigError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def base(**over):
    cfg = {"method": "sft", "model": {"name": "m"}, "data": {"dataset": "arc"}}
    cfg.update(over)
    return cfg


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_examples_are_valid(path):
    assert load_config(path).method


def test_unknown_key_is_rejected_with_suggestion():
    raw = base(train={"learning_rte": 1e-4})
    with pytest.raises(ConfigError, match="learning_rate"):
        from_dict(raw)


def test_legacy_key_names_are_not_silently_ignored():
    raw = base(data={"dataset": "arc", "dataset_name": "allenai/ai2_arc"})
    with pytest.raises(ConfigError, match="dataset_name"):
        from_dict(raw)


def test_missing_required_key():
    with pytest.raises(ConfigError, match="model"):
        from_dict({"method": "sft", "data": {"dataset": "arc"}})


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("train", "batch_size", "8"), ("train", "learning_rate", True), ("model", "name", 3)],
)
def test_wrong_types(section, key, value):
    with pytest.raises(ConfigError):
        from_dict(base(**{section: {**({"name": "m"} if section == "model" else {}), key: value}}))


def test_integer_is_accepted_for_float_field():
    cfg = from_dict(base(train={"learning_rate": 1}))
    assert cfg.train.learning_rate == 1.0


def test_yaml_scientific_notation_without_dot_is_accepted(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "method: sft\nmodel: {name: m}\ndata: {dataset: arc}\ntrain: {learning_rate: 3e-4}\n",
        encoding="utf-8",
    )
    assert load_config(p).train.learning_rate == pytest.approx(3e-4)


@pytest.mark.parametrize("bad", ["fast", "nan"])
def test_non_numeric_strings_still_rejected_for_floats(bad):
    with pytest.raises(ConfigError):
        from_dict(base(train={"learning_rate": bad}))


def test_bad_method():
    with pytest.raises(ConfigError, match="method"):
        from_dict(base(method="ppo"))


def test_grpo_requires_rewards():
    with pytest.raises(ConfigError, match="rewards"):
        from_dict(base(method="grpo"))


def test_rewards_rejected_outside_grpo():
    with pytest.raises(ConfigError, match="only apply"):
        from_dict(base(rewards=[{"name": "answer_correctness"}]))


def test_grpo_batch_must_divide_generations():
    raw = base(
        method="grpo",
        rewards=[{"name": "answer_correctness"}],
        train={"batch_size": 1, "grad_accum": 3, "num_generations": 4},
    )
    with pytest.raises(ConfigError, match="divisible"):
        from_dict(raw)


def test_override_sets_nested_value(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("method: sft\nmodel: {name: m}\ndata: {dataset: arc}\n", encoding="utf-8")
    cfg = load_config(p, ["train.learning_rate=3e-4", "adapter.type=none"])
    assert cfg.train.learning_rate == pytest.approx(3e-4)
    assert cfg.adapter.type == "none"


def test_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1, 2", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(bad)


def test_round_trip():
    cfg = from_dict(base(train={"learning_rate": 1e-4}))
    assert from_dict(to_dict(cfg)) == cfg

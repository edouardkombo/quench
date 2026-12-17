import json

import pytest
import yaml

from quench.analysis import learnability
from quench.analysis.sampler import hf_sampler
from quench.cli import main
from quench.config import to_dict
from tests.conftest import msg
from tests.test_train import GRPO_REWARDS, make_cfg


@pytest.fixture
def cfg(tiny_model_dir, grpo_data, tmp_path):
    return make_cfg(tiny_model_dir, grpo_data, "grpo", tmp_path / "out", rewards=GRPO_REWARDS)


def test_sampler_returns_k_strings_per_prompt(cfg):
    sample = hf_sampler(cfg, batch_prompts=2)
    prompts = [[msg("user", f"{i}+1")] for i in range(3)]
    out = sample(prompts, 2)
    assert len(out) == 3
    assert all(len(group) == 2 for group in out)
    assert all(isinstance(text, str) for group in out for text in group)


def test_probe_runs_against_a_real_model(cfg):
    rows = [{"prompt": [msg("user", f"{i}+1")], "answer": str(i + 1)} for i in range(4)]
    result = learnability.probe(cfg.rewards, rows, hf_sampler(cfg), 2)
    assert result.prompts == 4
    assert result.group_size == 2
    assert 0.0 <= result.flat_share <= 1.0
    assert result.pass_rate is not None
    assert result.solved + result.hopeless + result.learnable <= result.prompts


def test_probe_command_writes_a_curriculum(cfg, tmp_path, capsys):
    config_path = tmp_path / "probe.yaml"
    config_path.write_text(yaml.safe_dump(to_dict(cfg)), encoding="utf-8")
    out = tmp_path / "curriculum.jsonl"

    code = main(["probe", str(config_path), "--prompts", "4", "--samples", "2", "--out", str(out)])

    assert code in (0, 1)
    assert out.is_file()
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert all({"prompt", "answer"} <= row.keys() for row in kept)
    assert "groups with zero learning signal" in capsys.readouterr().out

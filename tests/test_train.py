import json

import pytest
import torch

from quench.config import from_dict
from quench.errors import ConfigError, DataError, SetupError
from quench.train import builder, precision, run, training_arguments
from tests.conftest import msg, write_jsonl


def make_cfg(model_dir, data_path, method, out, **extra):
    raw = {
        "method": method,
        "model": {"name": model_dir, "max_seq_length": 128, "precision": "fp32"},
        "adapter": {"type": "none"},
        "data": {"dataset": f"json:{data_path}"},
        "train": {
            "output_dir": str(out),
            "max_steps": 2,
            "learning_rate": 1e-3,
            "batch_size": 2,
            "grad_accum": 1,
            "logging_steps": 1,
            "save_strategy": "no",
            "gradient_checkpointing": False,
            "max_prompt_length": 48,
            "max_completion_length": 12,
            "num_generations": 2,
        },
    }
    for section, values in extra.items():
        raw[section] = {**raw.get(section, {}), **values} if isinstance(values, dict) else values
    return from_dict(raw)


@pytest.fixture
def sft_data(tmp_path):
    rows = [
        {"prompt": [msg("user", f"say {i}")], "completion": [msg("assistant", f"ok {i}")]}
        for i in range(8)
    ]
    return write_jsonl(tmp_path / "sft.jsonl", rows)


@pytest.fixture
def pref_data(tmp_path):
    rows = [
        {
            "prompt": [msg("user", f"q{i}")],
            "chosen": [msg("assistant", "good answer")],
            "rejected": [msg("assistant", "bad")],
        }
        for i in range(8)
    ]
    return write_jsonl(tmp_path / "pref.jsonl", rows)


@pytest.fixture
def grpo_data(tmp_path):
    rows = [{"prompt": [msg("user", f"{i}+1")], "answer": str(i + 1)} for i in range(8)]
    return write_jsonl(tmp_path / "grpo.jsonl", rows)


@pytest.fixture
def kto_data(tmp_path):
    rows = [
        {
            "prompt": [msg("user", f"q{i}")],
            "completion": [msg("assistant", "yes" if i % 2 else "no")],
            "label": bool(i % 2),
        }
        for i in range(8)
    ]
    return write_jsonl(tmp_path / "kto.jsonl", rows)


GRPO_REWARDS = [
    {"name": "answer_correctness", "weight": 1.0},
    {"name": "reasoning_tags", "weight": 0.5},
]


@pytest.mark.parametrize("method", ["sft", "dpo", "orpo", "kto", "grpo"])
def test_every_method_builds_a_valid_trl_config(tmp_path, method):
    extra = {"rewards": GRPO_REWARDS} if method == "grpo" else {}
    cfg = make_cfg("unused", tmp_path / "x.jsonl", method, tmp_path / "o", **extra)
    config_cls, _ = builder._config_class(method)
    args = training_arguments(cfg, precision.resolve("fp32"), config_cls)
    assert args.learning_rate == 1e-3
    assert args.per_device_train_batch_size == 2
    if method == "grpo":
        assert args.reward_weights == [1.0, 0.5]
        assert args.num_generations == 2


def test_unsupported_trl_field_is_a_loud_error(tmp_path):
    import dataclasses

    @dataclasses.dataclass
    class Narrow:
        learning_rate: float = 0.0

    assert builder._checked(Narrow, {"learning_rate": 1.0}).learning_rate == 1.0
    with pytest.raises(SetupError, match="does not accept"):
        builder._checked(Narrow, {"learning_rate": 1.0, "removed_option": 1})


def test_precision_requests_are_honest_on_cpu():
    if torch.cuda.is_available():
        pytest.skip("needs a CPU-only machine")
    assert precision.resolve("auto").name == "fp32"
    with pytest.raises(SetupError):
        precision.resolve("bf16")
    with pytest.raises(SetupError):
        precision.resolve("fp16")


def test_qlora_without_gpu_fails_before_loading_weights(tmp_path):
    if torch.cuda.is_available():
        pytest.skip("needs a CPU-only machine")
    from quench.train.adapters import quantization_config

    cfg = make_cfg("m", tmp_path / "x", "sft", tmp_path / "o", adapter={"type": "qlora"})
    with pytest.raises(SetupError, match="CUDA"):
        quantization_config(cfg.adapter, torch.float32)


@pytest.mark.parametrize("kind", ["lora", "dora", "p_tuning", "prefix_tuning"])
def test_adapter_configs_build(kind):
    from quench.config import AdapterConfig
    from quench.train.adapters import build_peft_config

    assert build_peft_config(AdapterConfig(type=kind)) is not None
    assert build_peft_config(AdapterConfig(type="none")) is None


def test_dataset_method_mismatch_is_caught(tmp_path):
    from quench.data import load_splits

    cfg = from_dict({"method": "dpo", "model": {"name": "m"}, "data": {"dataset": "gsm8k"}})
    with pytest.raises(DataError, match="needs 'preference'"):
        load_splits(cfg)


def test_missing_columns_are_caught(tmp_path, sft_data):
    from quench.data import load_splits

    cfg = make_cfg("m", sft_data, "dpo", tmp_path / "o")
    with pytest.raises(DataError, match="lacks column"):
        load_splits(cfg)


def test_missing_data_file(tmp_path):
    from quench.data import load_splits

    cfg = make_cfg("m", tmp_path / "absent.jsonl", "sft", tmp_path / "o")
    with pytest.raises(DataError, match="not found"):
        load_splits(cfg)


def _assert_saved(out):
    assert (out / "quench_run.json").is_file()
    manifest = json.loads((out / "quench_run.json").read_text(encoding="utf-8"))
    assert manifest["config"]["method"]
    assert any(out.glob("*.safetensors")) or any(out.glob("*.bin"))


def test_sft_trains_end_to_end_on_cpu(tiny_model_dir, sft_data, tmp_path):
    out = tmp_path / "sft-out"
    _assert_saved(run(make_cfg(tiny_model_dir, sft_data, "sft", out)))


def test_sft_with_lora_saves_an_adapter(tiny_model_dir, sft_data, tmp_path, lora_targets):
    out = tmp_path / "lora-out"
    cfg = make_cfg(
        tiny_model_dir,
        sft_data,
        "sft",
        out,
        adapter={"type": "lora", "r": 4, "target_modules": lora_targets},
    )
    run(cfg)
    assert (out / "adapter_config.json").is_file()


def test_dpo_trains_end_to_end_on_cpu(tiny_model_dir, pref_data, tmp_path):
    out = tmp_path / "dpo-out"
    _assert_saved(run(make_cfg(tiny_model_dir, pref_data, "dpo", out, train={"beta": 0.2})))


def test_grpo_trains_end_to_end_on_cpu(tiny_model_dir, grpo_data, tmp_path):
    out = tmp_path / "grpo-out"
    cfg = make_cfg(tiny_model_dir, grpo_data, "grpo", out, rewards=GRPO_REWARDS)
    _assert_saved(run(cfg))


def test_bad_config_never_reaches_trl():
    with pytest.raises(ConfigError):
        from_dict({"method": "grpo", "model": {"name": "m"}, "data": {"dataset": "gsm8k"}})

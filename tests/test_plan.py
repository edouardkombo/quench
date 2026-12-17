import pytest

from quench.analysis.plan import (
    adapter_params,
    count_params,
    load_shape,
    make_plan,
    render,
    shape_from_config,
)
from quench.config import from_dict
from quench.errors import PlanError

QWEN_1_5B = {
    "model_type": "qwen2",
    "hidden_size": 1536,
    "num_hidden_layers": 28,
    "vocab_size": 151936,
    "intermediate_size": 8960,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "tie_word_embeddings": True,
}
LLAMA_3B = {
    "model_type": "llama",
    "hidden_size": 3072,
    "num_hidden_layers": 28,
    "vocab_size": 128256,
    "intermediate_size": 8192,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
}
LLAMA_8B = {
    "model_type": "llama",
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "vocab_size": 128256,
    "intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "tie_word_embeddings": False,
}
MISTRAL_7B = {
    "model_type": "mistral",
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "vocab_size": 32000,
    "intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "tie_word_embeddings": False,
}
GIB = 2**30


def cfg(method="sft", adapter="lora", **extra):
    raw = {
        "method": method,
        "model": {"name": "m"},
        "adapter": {"type": adapter, "r": 16},
        "data": {"dataset": "arc"},
        "train": {"batch_size": 2, "grad_accum": 4, "num_generations": 4, "epochs": 1},
    }
    if method == "grpo":
        raw["rewards"] = [{"name": "answer_correctness"}]
    for k, v in extra.items():
        raw[k] = {**raw.get(k, {}), **v}
    return from_dict(raw)


@pytest.mark.parametrize(
    ("config", "published"),
    [(QWEN_1_5B, 1.54e9), (LLAMA_3B, 3.21e9), (LLAMA_8B, 8.03e9), (MISTRAL_7B, 7.24e9)],
    ids=["qwen2.5-1.5b", "llama-3.2-3b", "llama-3.1-8b", "mistral-7b"],
)
def test_parameter_counts_match_published_sizes(config, published):
    total, _ = count_params(shape_from_config(config))
    assert total == pytest.approx(published, rel=0.01)


def test_lora_parameter_count_is_exact():
    assert adapter_params(shape_from_config(QWEN_1_5B), "lora", 16, "all-linear") == 18_464_768


def test_dora_adds_magnitude_vectors():
    s = shape_from_config(QWEN_1_5B)
    assert adapter_params(s, "dora", 16, "all-linear") > adapter_params(s, "lora", 16, "all-linear")


def test_adapter_target_subset_and_unknown_names():
    s = shape_from_config(QWEN_1_5B)
    q_only = adapter_params(s, "lora", 8, ["q_proj"])
    assert q_only == 8 * (1536 + 1536) * 28
    with pytest.raises(PlanError, match="c_attn"):
        adapter_params(s, "lora", 8, ["c_attn"])


def test_unsupported_architecture_is_an_explicit_error():
    with pytest.raises(PlanError, match="model_type"):
        shape_from_config({"model_type": "mamba"})
    with pytest.raises(PlanError, match="hidden_size"):
        shape_from_config({"model_type": "llama"})


def test_full_finetune_of_8b_cannot_fit_on_24_gib():
    plan = make_plan(cfg(adapter="none"), shape_from_config(LLAMA_8B), gpu_gib=24)
    assert plan.impossible
    assert plan.floor_bytes / GIB == pytest.approx(89.7, abs=0.2)
    assert "IMPOSSIBLE" in render(plan)


def test_qlora_8b_fits_on_24_gib_at_the_floor():
    plan = make_plan(cfg(adapter="qlora"), shape_from_config(LLAMA_8B), gpu_gib=24)
    assert not plan.impossible
    assert plan.weight_bytes / GIB < 6


def test_lora_floor_is_dominated_by_base_weights():
    plan = make_plan(cfg(), shape_from_config(QWEN_1_5B))
    assert plan.weight_bytes == pytest.approx(1.54e9 * 2, rel=0.01)
    assert plan.trainable_state_bytes == plan.trainable_params * 16
    assert plan.gpu_bytes is None and not plan.impossible


def test_reference_model_copy_only_when_full_finetuning():
    s = shape_from_config(QWEN_1_5B)
    full = make_plan(cfg("dpo", "none"), s)
    lora = make_plan(cfg("dpo", "lora"), s)
    assert full.reference_bytes == full.weight_bytes
    assert lora.reference_bytes == 0
    assert make_plan(cfg("grpo", "none"), s).reference_bytes == 0
    assert make_plan(cfg("grpo", "none", train={"beta": 0.04}), s).reference_bytes > 0


def test_fp32_doubles_weight_bytes():
    s = shape_from_config(QWEN_1_5B)
    half = make_plan(cfg(), s).weight_bytes
    full = make_plan(cfg(model={"precision": "fp32"}), s).weight_bytes
    assert full == pytest.approx(2 * half)


def test_step_counts():
    s = shape_from_config(QWEN_1_5B)
    sft = make_plan(cfg(), s, n_samples=1000)
    assert sft.steps == 125 and sft.prompts_per_step is None
    grpo = make_plan(cfg("grpo"), s, n_samples=1000)
    assert grpo.prompts_per_step == 2
    assert grpo.steps == 500
    assert make_plan(cfg(train={"max_steps": 7}), s, n_samples=1000).steps == 7
    assert make_plan(cfg(), s).steps is None


def test_local_config_json_is_read(tmp_path):
    import json

    (tmp_path / "config.json").write_text(json.dumps(QWEN_1_5B), encoding="utf-8")
    assert load_shape(str(tmp_path)).layers == 28

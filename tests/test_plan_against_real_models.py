import pytest

from quench.analysis.plan import adapter_params, count_params, shape_from_config
from tests.conftest import build_tiny_model

LAYERED = ("llama", "mistral")


@pytest.fixture(params=LAYERED)
def tiny(request):
    model = build_tiny_model(request.param)
    return request.param, model, shape_from_config(model.config.to_dict())


def test_parameter_count_equals_the_instantiated_model(tiny):
    _, model, shape = tiny
    total, linear = count_params(shape)
    assert total == sum(p.numel() for p in model.parameters())
    assert linear == sum(
        m.weight.numel()
        for name, m in model.named_modules()
        if name.endswith(
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        )
    )


def test_lora_parameter_count_equals_peft(tiny):
    from peft import LoraConfig, get_peft_model

    _, model, shape = tiny
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules="all-linear"))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable == adapter_params(shape, "lora", 4, "all-linear")


def test_dora_parameter_count_equals_peft(tiny):
    from peft import LoraConfig, get_peft_model

    _, model, shape = tiny
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules="all-linear", use_dora=True))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable == adapter_params(shape, "dora", 4, "all-linear")


def test_selected_modules_equal_peft(tiny):
    from peft import LoraConfig, get_peft_model

    _, model, shape = tiny
    targets = ["q_proj", "v_proj"]
    peft_model = get_peft_model(model, LoraConfig(r=8, target_modules=targets))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable == adapter_params(shape, "lora", 8, targets)

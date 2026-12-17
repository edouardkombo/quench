from __future__ import annotations

from typing import Any

import torch
from peft import LoraConfig, PeftConfig, PrefixTuningConfig, PromptEncoderConfig, TaskType

from quench.config import AdapterConfig
from quench.errors import SetupError


def build_peft_config(adapter: AdapterConfig) -> PeftConfig | None:
    kind = adapter.type
    if kind == "none":
        return None
    if kind in ("lora", "qlora", "dora"):
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=adapter.r,
            lora_alpha=adapter.alpha,
            lora_dropout=adapter.dropout,
            bias="none",
            target_modules=adapter.target_modules,
            use_dora=kind == "dora",
        )
    if kind == "p_tuning":
        return PromptEncoderConfig(
            task_type=TaskType.CAUSAL_LM, num_virtual_tokens=adapter.num_virtual_tokens
        )
    if kind == "prefix_tuning":
        return PrefixTuningConfig(
            task_type=TaskType.CAUSAL_LM, num_virtual_tokens=adapter.num_virtual_tokens
        )
    raise SetupError(f"unsupported adapter type {kind!r}")


def quantization_config(adapter: AdapterConfig, compute_dtype: torch.dtype) -> Any | None:
    if adapter.type != "qlora":
        return None
    if not torch.cuda.is_available():
        raise SetupError("qlora needs a CUDA GPU")
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise SetupError("qlora needs transformers with bitsandbytes support") from exc
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise SetupError("qlora needs bitsandbytes: pip install 'bitsandbytes>=0.43'") from exc
    bnb_config: Any = BitsAndBytesConfig
    return bnb_config(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

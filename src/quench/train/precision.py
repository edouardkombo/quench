from __future__ import annotations

from dataclasses import dataclass

import torch

from quench.errors import SetupError


@dataclass(frozen=True, slots=True)
class Precision:
    name: str
    dtype: torch.dtype
    bf16: bool
    fp16: bool


_TABLE = {
    "bf16": Precision("bf16", torch.bfloat16, True, False),
    "fp16": Precision("fp16", torch.float16, False, True),
    "fp32": Precision("fp32", torch.float32, False, False),
}


def resolve(requested: str) -> Precision:
    cuda = torch.cuda.is_available()
    if requested == "auto":
        if cuda and torch.cuda.is_bf16_supported():
            return _TABLE["bf16"]
        return _TABLE["fp16"] if cuda else _TABLE["fp32"]
    if requested == "bf16" and not (cuda and torch.cuda.is_bf16_supported()):
        raise SetupError("precision bf16 needs a GPU with bfloat16 support; use 'auto' or 'fp32'")
    if requested == "fp16" and not cuda:
        raise SetupError("precision fp16 needs a CUDA GPU; use 'auto' or 'fp32'")
    return _TABLE[requested]

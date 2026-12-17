from __future__ import annotations

import importlib.metadata
import platform
from dataclasses import dataclass

TESTED_TRL = "0.25.1"


@dataclass(frozen=True, slots=True)
class Finding:
    level: str
    message: str


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_findings() -> list[Finding]:
    try:
        import torch
    except ImportError as exc:
        return [Finding("warn", f"torch unavailable ({exc}); plan, audit and rewards still work")]
    out = [Finding("info", f"torch {torch.__version__}")]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out.append(Finding("info", f"gpu {props.name}, {props.total_memory / 2**30:.1f} GiB"))
        if not torch.cuda.is_bf16_supported():
            out.append(Finding("warn", "gpu has no bfloat16; training falls back to fp16"))
    else:
        out.append(Finding("warn", "no CUDA GPU found; only tiny models are practical on CPU"))
    return out


def inspect_environment() -> list[Finding]:
    out = [Finding("info", f"python {platform.python_version()} on {platform.system()}")]
    out += _torch_findings()
    for pkg in ("transformers", "trl", "peft", "datasets"):
        v = _version(pkg)
        out.append(
            Finding("info", f"{pkg} {v}")
            if v
            else Finding(
                "warn", f"{pkg} is not installed (needed for training: pip install -e '.[train]')"
            )
        )
    trl = _version("trl")
    if trl and trl != TESTED_TRL:
        out.append(Finding("warn", f"trl {trl} installed; Quench is verified against {TESTED_TRL}"))
    bnb = _version("bitsandbytes")
    out.append(
        Finding("info", f"bitsandbytes {bnb}" if bnb else "bitsandbytes absent (qlora disabled)")
    )
    return out


def has_errors(findings: list[Finding]) -> bool:
    return any(f.level == "error" for f in findings)

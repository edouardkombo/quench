from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
import json
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from quench import rewards as reward_registry
from quench.config import RunConfig, to_dict
from quench.data import load_splits
from quench.errors import SetupError
from quench.train import adapters, precision

_TRL_CLASSES = {
    "sft": ("SFTConfig", "SFTTrainer"),
    "dpo": ("DPOConfig", "DPOTrainer"),
    "orpo": ("ORPOConfig", "ORPOTrainer"),
    "kto": ("KTOConfig", "KTOTrainer"),
    "grpo": ("GRPOConfig", "GRPOTrainer"),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(cfg: RunConfig) -> PreTrainedTokenizerBase:
    loader: Any = AutoTokenizer
    tok: PreTrainedTokenizerBase = loader.from_pretrained(
        cfg.model.name, trust_remote_code=cfg.model.trust_remote_code
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if cfg.method == "grpo":
        tok.padding_side = "left"
    return tok


def load_model(cfg: RunConfig, prec: precision.Precision) -> torch.nn.Module:
    kwargs: dict[str, Any] = {"trust_remote_code": cfg.model.trust_remote_code}
    dtype_key = (
        "dtype"
        if Version(importlib.metadata.version("transformers")) >= Version("4.56")
        else "torch_dtype"
    )
    kwargs[dtype_key] = prec.dtype
    if cfg.model.attn_implementation:
        kwargs["attn_implementation"] = cfg.model.attn_implementation
    quant = adapters.quantization_config(cfg.adapter, prec.dtype)
    if quant is not None:
        kwargs["quantization_config"] = quant
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    return AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)


def _config_class(method: str) -> tuple[type, type]:
    import trl

    cfg_name, trainer_name = _TRL_CLASSES[method]
    try:
        return getattr(trl, cfg_name), getattr(trl, trainer_name)
    except AttributeError as exc:
        raise SetupError(
            f"installed trl {_trl_version()} has no {cfg_name}/{trainer_name}; "
            "upgrade with: pip install -U trl"
        ) from exc


def _trl_version() -> str:
    return importlib.metadata.version("trl")


def _checked(cls: type, kwargs: dict[str, Any]) -> Any:
    accepted = {f.name for f in dataclasses.fields(cls)}
    rejected = sorted(set(kwargs) - accepted)
    if rejected:
        raise SetupError(
            f"trl {_trl_version()} {cls.__name__} does not accept {', '.join(rejected)}; "
            "this Quench release was verified against trl 0.25.1"
        )
    return cls(**kwargs)


def training_arguments(cfg: RunConfig, prec: precision.Precision, config_cls: type) -> Any:
    t = cfg.train
    kwargs: dict[str, Any] = {
        "output_dir": t.output_dir,
        "num_train_epochs": t.epochs,
        "max_steps": t.max_steps,
        "learning_rate": t.learning_rate,
        "per_device_train_batch_size": t.batch_size,
        "gradient_accumulation_steps": t.grad_accum,
        "warmup_ratio": t.warmup_ratio,
        "weight_decay": t.weight_decay,
        "lr_scheduler_type": t.lr_scheduler,
        "max_grad_norm": t.max_grad_norm,
        "logging_steps": t.logging_steps,
        "save_strategy": t.save_strategy,
        "eval_strategy": t.eval_strategy,
        "seed": t.seed,
        "gradient_checkpointing": t.gradient_checkpointing,
        "report_to": t.report_to,
        "bf16": prec.bf16,
        "fp16": prec.fp16,
        "use_cpu": not torch.cuda.is_available(),
    }
    if cfg.method == "sft":
        kwargs.update(max_length=cfg.model.max_seq_length, packing=t.packing)
    elif cfg.method in ("dpo", "orpo", "kto"):
        kwargs.update(
            max_length=cfg.model.max_seq_length,
            max_prompt_length=min(t.max_prompt_length, cfg.model.max_seq_length // 2),
        )
        if t.beta is not None:
            kwargs["beta"] = t.beta
    else:
        kwargs.update(
            num_generations=t.num_generations,
            max_prompt_length=t.max_prompt_length,
            max_completion_length=t.max_completion_length,
            reward_weights=[r.weight for r in cfg.rewards],
        )
        if t.beta is not None:
            kwargs["beta"] = t.beta
    return _checked(config_cls, kwargs)


def build_trainer(cfg: RunConfig) -> Any:
    seed_everything(cfg.train.seed)
    prec = precision.resolve(cfg.model.precision)
    config_cls, trainer_cls = _config_class(cfg.method)
    args = training_arguments(cfg, prec, config_cls)
    tokenizer = load_tokenizer(cfg)
    train_ds, eval_ds = load_splits(cfg)
    model = load_model(cfg, prec)

    kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": adapters.build_peft_config(cfg.adapter),
    }
    params = inspect.signature(trainer_cls).parameters
    kwargs["processing_class" if "processing_class" in params else "tokenizer"] = tokenizer
    if cfg.method == "grpo":
        fns, _ = reward_registry.build_all(cfg.rewards)
        kwargs["reward_funcs"] = fns
    if kwargs["peft_config"] is None:
        del kwargs["peft_config"]
    if eval_ds is None:
        del kwargs["eval_dataset"]
    return trainer_cls(**kwargs)


def run(cfg: RunConfig) -> Path:
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(cfg)
    _write_manifest(cfg, out)
    trainer.train(resume_from_checkpoint=cfg.train.resume_from)
    trainer.save_model(str(out))
    if getattr(trainer, "processing_class", None) is not None:
        trainer.processing_class.save_pretrained(str(out))
    return out


def _write_manifest(cfg: RunConfig, out: Path) -> None:
    versions: dict[str, str | None] = {}
    for pkg in ("quench-llm", "torch", "transformers", "trl", "peft", "datasets"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    manifest = {
        "config": to_dict(cfg),
        "versions": versions,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
    }
    (out / "quench_run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

from __future__ import annotations

import difflib
import math
import os
import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from quench.errors import ConfigError

METHODS = ("sft", "dpo", "orpo", "kto", "grpo")
ADAPTERS = ("none", "lora", "qlora", "dora", "p_tuning", "prefix_tuning")
PRECISIONS = ("auto", "bf16", "fp16", "fp32")


@dataclass
class ModelConfig:
    name: str
    max_seq_length: int = 2048
    precision: str = "auto"
    trust_remote_code: bool = False
    attn_implementation: str | None = None


@dataclass
class AdapterConfig:
    type: str = "lora"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | str = "all-linear"
    num_virtual_tokens: int = 20


@dataclass
class DataConfig:
    dataset: str
    subset: str | None = None
    split: str | None = None
    eval_split: str | None = None
    max_samples: int | None = None
    max_eval_samples: int | None = None


@dataclass
class RewardSpec:
    name: str
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    output_dir: str = "outputs/run"
    epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2e-5
    batch_size: int = 1
    grad_accum: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_strategy: str = "epoch"
    eval_strategy: str = "no"
    seed: int = 42
    gradient_checkpointing: bool = True
    report_to: str = "none"
    resume_from: str | None = None
    beta: float | None = None
    packing: bool = False
    num_generations: int = 8
    max_prompt_length: int = 512
    max_completion_length: int = 512


@dataclass
class RunConfig:
    method: str
    model: ModelConfig
    data: DataConfig
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    rewards: list[RewardSpec] = field(default_factory=list)

    def validate(self) -> RunConfig:
        _validate(self)
        return self


def load_config(path: str | os.PathLike[str], overrides: list[str] | None = None) -> RunConfig:
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {p}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{p} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} must contain a mapping at the top level")
    for item in overrides or []:
        _apply_override(raw, item)
    return from_dict(raw)


def from_dict(raw: dict[str, Any]) -> RunConfig:
    cfg: RunConfig = _build(RunConfig, raw, "")
    return cfg.validate()


def to_dict(cfg: RunConfig) -> dict[str, Any]:
    dumped: dict[str, Any] = _dump(cfg)
    return dumped


def _dump(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _dump(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, list):
        return [_dump(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _dump(v) for k, v in obj.items()}
    return obj


def _apply_override(raw: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ConfigError(f"override {item!r} must look like section.key=value")
    key, _, value = item.partition("=")
    parts = key.strip().split(".")
    node = raw
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot override {key!r}: {part!r} is not a section")
        node = child
    try:
        node[parts[-1]] = yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override {item!r} has an unparsable value: {exc}") from exc


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} must be a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    for key in data:
        if key not in known:
            raise ConfigError(_unknown_key_message(key, known, path))
    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(data[f.name], hints[f.name], _join(path, f.name))
        elif f.default is MISSING and f.default_factory is MISSING:
            missing.append(f.name)
    if missing:
        raise ConfigError(f"{path or 'config'} is missing required key(s): {', '.join(missing)}")
    return cls(**kwargs)


def _unknown_key_message(key: str, known: set[str], path: str) -> str:
    where = path or "top level"
    close = difflib.get_close_matches(key, sorted(known), n=1)
    hint = f" Did you mean {close[0]!r}?" if close else f" Allowed: {', '.join(sorted(known))}."
    return f"unknown key {key!r} at {where}.{hint}"


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _coerce(value: Any, tp: Any, path: str) -> Any:
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        options = get_args(tp)
        if value is None and type(None) in options:
            return None
        for option in options:
            if option is type(None):
                continue
            try:
                return _coerce(value, option, path)
            except ConfigError:
                continue
        raise ConfigError(f"{path}: {value!r} is not a valid value")
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path} must be a list")
        (item_tp,) = get_args(tp)
        return [_coerce(v, item_tp, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path} must be a mapping")
        return dict(value)
    if is_dataclass(tp):
        return _build(typing.cast(type, tp), value, path)
    if tp is Any:
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path} must be true or false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path} must be an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, str):
            # YAML 1.1 reads `3e-4` (no dot) as a string
            try:
                value = float(value)
            except ValueError:
                raise ConfigError(f"{path} must be a number, got {value!r}") from None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
            raise ConfigError(f"{path} must be a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported type {tp}")


def _validate(cfg: RunConfig) -> None:
    if cfg.method not in METHODS:
        raise ConfigError(f"method must be one of {', '.join(METHODS)}; got {cfg.method!r}")
    if cfg.adapter.type not in ADAPTERS:
        raise ConfigError(
            f"adapter.type must be one of {', '.join(ADAPTERS)}; got {cfg.adapter.type!r}"
        )
    if cfg.model.precision not in PRECISIONS:
        raise ConfigError(f"model.precision must be one of {', '.join(PRECISIONS)}")
    t = cfg.train
    for name in ("batch_size", "grad_accum", "logging_steps"):
        if getattr(t, name) < 1:
            raise ConfigError(f"train.{name} must be at least 1")
    if t.learning_rate <= 0:
        raise ConfigError("train.learning_rate must be positive")
    if t.max_steps == 0 or t.max_steps < -1:
        raise ConfigError("train.max_steps must be -1 (use epochs) or a positive integer")
    if t.max_steps == -1 and t.epochs <= 0:
        raise ConfigError("train.epochs must be positive when train.max_steps is -1")
    if cfg.model.max_seq_length < 16:
        raise ConfigError("model.max_seq_length is unreasonably small")
    if cfg.adapter.type in ("lora", "qlora", "dora") and cfg.adapter.r < 1:
        raise ConfigError("adapter.r must be at least 1")
    if cfg.data.max_samples is not None and cfg.data.max_samples < 1:
        raise ConfigError("data.max_samples must be at least 1")
    if cfg.method == "grpo":
        _validate_grpo(cfg)
    elif cfg.rewards:
        raise ConfigError(f"rewards only apply to method 'grpo', not {cfg.method!r}")
    if t.beta is not None and cfg.method in ("sft",):
        raise ConfigError("train.beta does not apply to sft")


def _validate_grpo(cfg: RunConfig) -> None:
    t = cfg.train
    if not cfg.rewards:
        raise ConfigError("method 'grpo' needs at least one entry under rewards")
    if t.num_generations < 2:
        raise ConfigError("train.num_generations must be at least 2 for group-relative advantages")
    if t.max_prompt_length + t.max_completion_length > cfg.model.max_seq_length:
        raise ConfigError(
            f"train.max_prompt_length + train.max_completion_length = "
            f"{t.max_prompt_length + t.max_completion_length} exceeds "
            f"model.max_seq_length = {cfg.model.max_seq_length}"
        )
    world = int(os.environ.get("WORLD_SIZE", "1"))
    generated_per_step = t.batch_size * t.grad_accum * world
    if generated_per_step % t.num_generations:
        raise ConfigError(
            f"batch_size * grad_accum * world_size = {generated_per_step} must be divisible by "
            f"num_generations = {t.num_generations}"
        )
    if sum(abs(r.weight) for r in cfg.rewards) == 0:
        raise ConfigError("at least one reward needs a non-zero weight")

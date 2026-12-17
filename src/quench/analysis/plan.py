from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quench.config import RunConfig
from quench.errors import PlanError

GIB = 2**30
LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SUPPORTED_TYPES = ("llama", "qwen2", "qwen3", "mistral", "gemma", "gemma2", "phi3")


@dataclass(frozen=True, slots=True)
class ModelShape:
    hidden: int
    layers: int
    vocab: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    tied: bool
    qkv_bias: bool


def shape_from_config(raw: dict[str, Any]) -> ModelShape:
    kind = raw.get("model_type")
    if kind not in SUPPORTED_TYPES:
        raise PlanError(
            f"cannot plan model_type {kind!r}; supported: {', '.join(SUPPORTED_TYPES)}. "
            "Skip `plan` for this model."
        )
    try:
        hidden = int(raw["hidden_size"])
        heads = int(raw["num_attention_heads"])
        return ModelShape(
            hidden=hidden,
            layers=int(raw["num_hidden_layers"]),
            vocab=int(raw["vocab_size"]),
            intermediate=int(raw["intermediate_size"]),
            heads=heads,
            kv_heads=int(raw.get("num_key_value_heads") or heads),
            head_dim=int(raw.get("head_dim") or hidden // heads),
            tied=bool(raw.get("tie_word_embeddings", False)),
            qkv_bias=kind == "qwen2" or bool(raw.get("attention_bias", False)),
        )
    except KeyError as exc:
        raise PlanError(f"model config lacks {exc.args[0]!r}") from exc


def load_shape(name: str) -> ModelShape:
    local = Path(name) / "config.json"
    if local.is_file():
        return shape_from_config(json.loads(local.read_text(encoding="utf-8")))
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(name, "config.json")
    except Exception as exc:
        raise PlanError(f"could not fetch config.json for {name!r}: {exc}") from exc
    return shape_from_config(json.loads(Path(path).read_text(encoding="utf-8")))


def linear_shapes(s: ModelShape) -> dict[str, tuple[int, int]]:
    q_out, kv_out = s.heads * s.head_dim, s.kv_heads * s.head_dim
    return {
        "q_proj": (s.hidden, q_out),
        "k_proj": (s.hidden, kv_out),
        "v_proj": (s.hidden, kv_out),
        "o_proj": (q_out, s.hidden),
        "gate_proj": (s.hidden, s.intermediate),
        "up_proj": (s.hidden, s.intermediate),
        "down_proj": (s.intermediate, s.hidden),
    }


def count_params(s: ModelShape) -> tuple[int, int]:
    """Return (total parameters, parameters inside the per-layer linear weights)."""
    linear = sum(i * o for i, o in linear_shapes(s).values()) * s.layers
    bias = (s.heads * s.head_dim + 2 * s.kv_heads * s.head_dim) * s.layers if s.qkv_bias else 0
    norms = (2 * s.layers + 1) * s.hidden
    embed = s.vocab * s.hidden
    head = 0 if s.tied else embed
    return linear + bias + norms + embed + head, linear


def adapter_params(s: ModelShape, kind: str, r: int, targets: list[str] | str) -> int | None:
    if kind not in ("lora", "qlora", "dora"):
        return None
    shapes = linear_shapes(s)
    names = list(shapes) if targets == "all-linear" else list(targets)
    unknown = [n for n in names if n not in shapes]
    if unknown:
        raise PlanError(f"cannot size adapter on {unknown}; use all-linear or {list(shapes)}")
    per_layer = sum(r * (shapes[n][0] + shapes[n][1]) for n in names)
    if kind == "dora":
        per_layer += sum(shapes[n][1] for n in names)
    return per_layer * s.layers


@dataclass(frozen=True, slots=True)
class Plan:
    total_params: int
    trainable_params: int | None
    weight_bytes: float
    trainable_state_bytes: float
    reference_bytes: float
    prompts_per_step: float | None
    steps: int | None
    gpu_bytes: float | None
    notes: tuple[str, ...]

    @property
    def floor_bytes(self) -> float:
        return self.weight_bytes + self.trainable_state_bytes + self.reference_bytes

    @property
    def impossible(self) -> bool:
        return self.gpu_bytes is not None and self.floor_bytes > self.gpu_bytes


def make_plan(
    cfg: RunConfig,
    shape: ModelShape,
    n_samples: int | None = None,
    gpu_gib: float | None = None,
) -> Plan:
    total, linear = count_params(shape)
    kind = cfg.adapter.type
    bytes_per = 4.0 if cfg.model.precision == "fp32" else 2.0
    notes: list[str] = []

    if kind == "qlora":
        weights = linear * 0.5 + (total - linear) * bytes_per
    else:
        weights = total * bytes_per

    trainable = adapter_params(shape, kind, cfg.adapter.r, cfg.adapter.target_modules)
    if kind == "none":
        state = total * bytes_per + total * 8.0
        trainable = total
    elif trainable is not None:
        state = trainable * 16.0
    else:
        state = 0.0
        notes.append(f"adapter {kind!r} is not sized; only base weights are counted")

    reference = 0.0
    needs_reference = cfg.method in ("dpo", "kto") or (
        cfg.method == "grpo" and (cfg.train.beta or 0.0) > 0.0
    )
    if needs_reference and kind == "none":
        reference = weights
        notes.append("full fine-tuning keeps a second frozen copy as the reference model")

    per_step = cfg.train.batch_size * cfg.train.grad_accum
    prompts_per_step = per_step / cfg.train.num_generations if cfg.method == "grpo" else None
    samples = n_samples if n_samples is not None else cfg.data.max_samples
    steps = None
    if cfg.train.max_steps > 0:
        steps = cfg.train.max_steps
    elif samples is not None:
        multiplier = cfg.train.num_generations if cfg.method == "grpo" else 1
        steps = math.ceil(samples * multiplier * cfg.train.epochs / per_step)

    notes.append(
        "floor = weights + trainable state; activations, logits and CUDA context come on top"
    )
    return Plan(
        total_params=total,
        trainable_params=trainable,
        weight_bytes=weights,
        trainable_state_bytes=state,
        reference_bytes=reference,
        prompts_per_step=prompts_per_step,
        steps=steps,
        gpu_bytes=gpu_gib * GIB if gpu_gib is not None else None,
        notes=tuple(notes),
    )


def detect_gpu_gib() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / GIB
    except Exception:
        return None
    return None


def render(plan: Plan) -> str:
    gib = 1 / GIB
    lines = [f"parameters          {plan.total_params / 1e9:.2f} B"]
    if plan.trainable_params is not None:
        share = plan.trainable_params / plan.total_params
        lines.append(f"trainable           {plan.trainable_params / 1e6:.2f} M  ({share:.2%})")
    lines += [
        f"weights             {plan.weight_bytes * gib:6.2f} GiB",
        f"trainable state     {plan.trainable_state_bytes * gib:6.2f} GiB  (grads + Adam; adapters add fp32 weights)",
    ]
    if plan.reference_bytes:
        lines.append(f"reference model     {plan.reference_bytes * gib:6.2f} GiB")
    lines.append(f"memory floor        {plan.floor_bytes * gib:6.2f} GiB")
    if plan.prompts_per_step is not None:
        lines.append(f"prompts per step    {plan.prompts_per_step:g}")
    if plan.steps is not None:
        lines.append(f"optimizer steps     {plan.steps}")
    if plan.gpu_bytes is not None:
        card = plan.gpu_bytes * gib
        if plan.impossible:
            lines.append(
                f"\nIMPOSSIBLE: the fixed state alone needs {plan.floor_bytes * gib:.1f} GiB, the card has {card:.1f} GiB"
            )
        else:
            used = plan.floor_bytes / plan.gpu_bytes
            lines.append(
                f"\nfixed state uses {used:.0%} of {card:.0f} GiB; activations decide the rest"
            )
    lines += [""] + [f"note: {n}" for n in plan.notes]
    return "\n".join(lines)

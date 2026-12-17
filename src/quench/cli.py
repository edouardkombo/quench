from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from quench import __version__, rewards
from quench.config import RunConfig, load_config, to_dict
from quench.errors import ConfigError, PlanError, QuenchError, SetupError


def _with_config(
    sub: argparse._SubParsersAction, name: str, help_text: str
) -> argparse.ArgumentParser:  # type: ignore[type-arg]
    p = sub.add_parser(name, help=help_text)
    p.add_argument("config")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return p


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quench",
        description="Know before you train: fine-tune LLMs from one validated config.",
    )
    p.add_argument("--version", action="version", version=f"quench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    _with_config(sub, "train", "validate a config and start training")

    check = _with_config(sub, "check", "validate a config and preview the data, without a model")
    check.add_argument("--rows", type=int, default=2)
    check.add_argument("--no-data", action="store_true", help="skip downloading the dataset")

    audit = _with_config(sub, "audit", "test whether the configured rewards can be gamed")
    audit.add_argument("--answer", default="42", help="reference answer used for the probes")

    plan = _with_config(
        sub, "plan", "compute the memory floor and step count, flag impossible runs"
    )
    plan.add_argument("--gpu-gib", type=float, help="card memory; detected when omitted")
    plan.add_argument("--samples", type=int, help="dataset size when data.max_samples is unset")

    probe = _with_config(sub, "probe", "sample the base model and measure GRPO learning signal")
    probe.add_argument("--prompts", type=int, default=64)
    probe.add_argument("--samples", type=int, help="samples per prompt (default: num_generations)")
    probe.add_argument("--temperature", type=float, default=1.0)
    probe.add_argument("--out", type=Path, help="write the learnable prompts as a JSONL curriculum")

    pre = _with_config(sub, "preflight", "run check, audit and plan together without a model")
    pre.add_argument("--gpu-gib", type=float)
    pre.add_argument("--samples", type=int)

    sub.add_parser("doctor", help="inspect the environment")
    sub.add_parser("datasets", help="list built-in datasets")
    sub.add_parser("rewards", help="list built-in reward functions")
    return p


def _require_training_stack() -> None:
    missing = [
        pkg
        for pkg in ("torch", "transformers", "datasets", "peft", "trl")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        raise SetupError(
            f"this command needs {', '.join(missing)}. Install the training stack with: "
            'pip install -e ".[train]"  (CPU-only PyTorch is much smaller: '
            "pip install torch --index-url https://download.pytorch.org/whl/cpu)"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except QuenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _plan(cfg: RunConfig, gpu_gib: float | None, samples: int | None) -> int:
    from quench.analysis import plan as planner

    shape = planner.load_shape(cfg.model.name)
    result = planner.make_plan(cfg, shape, samples, gpu_gib or planner.detect_gpu_gib())
    print(planner.render(result))
    return 1 if result.impossible else 0


def _audit(cfg: RunConfig, answer: str = "42") -> int:
    from quench.rewards.audit import audit, render

    ideal, rows = audit(cfg.rewards, answer)
    print(render(ideal, rows))
    return 1 if any(r.flagged for r in rows) else 0


def _validate_trainer_arguments(cfg: RunConfig) -> None:
    from quench.train import builder, precision

    rewards.build_all(cfg.rewards)
    config_cls, _ = builder._config_class(cfg.method)
    builder.training_arguments(cfg, precision.resolve(cfg.model.precision), config_cls)


def _check(cfg: RunConfig, rows: int, with_data: bool) -> int:
    _require_training_stack()
    _validate_trainer_arguments(cfg)
    print(json.dumps(to_dict(cfg), indent=2))
    if with_data:
        from quench.data import preview

        for row in preview(cfg, rows):
            print(json.dumps(row, indent=2, default=str))
    return 0


def _probe(args: argparse.Namespace, cfg: RunConfig) -> int:
    if cfg.method != "grpo":
        raise ConfigError("probe measures group-relative learning signal, so it needs method: grpo")
    _require_training_stack()
    from quench.analysis import learnability
    from quench.analysis.sampler import hf_sampler
    from quench.data import load_splits

    train, _ = load_splits(cfg)
    rows = [train[i] for i in range(min(args.prompts, len(train)))]
    k = args.samples or cfg.train.num_generations
    result = learnability.probe(cfg.rewards, rows, hf_sampler(cfg, args.temperature), k)
    print(learnability.render(result))
    if args.out:
        kept = learnability.write_curriculum(rows, result.learnable_indices, args.out)
        print(f"\nwrote {kept} learnable prompts to {args.out}")
        print(f"train on them with:  --set data.dataset=json:{args.out}")
    return 0 if result.verdict != "poor" else 1


def _preflight(args: argparse.Namespace, cfg: RunConfig) -> int:
    code = 0
    print("== check ==")
    try:
        _require_training_stack()
        _validate_trainer_arguments(cfg)
        print("config and trainer arguments are valid")
    except SetupError as exc:
        print(f"skipped trainer-argument check: {exc}")
    if cfg.method == "grpo":
        print("\n== reward audit ==")
        code |= _audit(cfg)
    print("\n== plan ==")
    try:
        code |= _plan(cfg, args.gpu_gib, args.samples)
    except PlanError as exc:
        print(f"skipped: {exc}")
    return code


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        from quench import doctor

        findings = doctor.inspect_environment()
        for f in findings:
            print(f"[{f.level:5}] {f.message}")
        return 1 if doctor.has_errors(findings) else 0
    if args.command == "datasets":
        from quench.data.registry import available

        for spec in available():
            print(f"{spec.name:<14}{spec.task:<12}{spec.hf_id:<52}{spec.description}")
        return 0
    if args.command == "rewards":
        print("\n".join(rewards.available()))
        return 0

    cfg = load_config(args.config, args.overrides)
    if args.command == "audit":
        return _audit(cfg, args.answer)
    if args.command == "plan":
        return _plan(cfg, args.gpu_gib, args.samples)
    if args.command == "probe":
        return _probe(args, cfg)
    if args.command == "preflight":
        return _preflight(args, cfg)
    if args.command == "check":
        return _check(cfg, args.rows, not args.no_data)

    _require_training_stack()
    from quench.train import run

    out = run(cfg)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

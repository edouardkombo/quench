from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from quench.config import RunConfig
from quench.data import registry
from quench.errors import DataError

if TYPE_CHECKING:
    from datasets import Dataset


def load_dataset(*args: Any, **kwargs: Any) -> Dataset:
    from datasets import load_dataset as _load

    return _load(*args, **kwargs)


def load_splits(cfg: RunConfig) -> tuple[Dataset, Dataset | None]:
    task = registry.TASK_FOR_METHOD[cfg.method]
    name = cfg.data.dataset
    if name.startswith("json:"):
        path = Path(name[5:])
        if not path.is_file():
            raise DataError(f"dataset file not found: {path}")
        raw = load_dataset("json", data_files=str(path), split="train")
        train = _validated(raw, task, name)
        return _limit(train, cfg.data.max_samples, cfg.train.seed), None

    spec = registry.get(name)
    if spec.task != task:
        raise DataError(
            f"dataset {name!r} is a {spec.task!r} dataset but method {cfg.method!r} needs {task!r}"
        )
    subset = cfg.data.subset or spec.subset
    train = _fetch(spec, subset, cfg.data.split or spec.split, cfg.data.max_samples, cfg.train.seed)
    evaluation = None
    if cfg.data.eval_split:
        evaluation = _fetch(
            spec, subset, cfg.data.eval_split, cfg.data.max_eval_samples, cfg.train.seed
        )
    return train, evaluation


def _fetch(
    spec: registry.DatasetSpec, subset: str | None, split: str, limit: int | None, seed: int
) -> Dataset:
    raw = load_dataset(spec.hf_id, subset, split=split)
    raw = _limit(raw, limit, seed)
    formatted = raw.map(spec.format, remove_columns=raw.column_names)
    return _validated(formatted, spec.task, spec.name)


def _limit(ds: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit >= len(ds):
        return ds
    return ds.shuffle(seed=seed).select(range(limit))


def _validated(ds: Dataset, task: str, name: str) -> Dataset:
    missing = registry.REQUIRED_COLUMNS[task] - set(ds.column_names)
    if missing:
        raise DataError(
            f"dataset {name!r} lacks column(s) {sorted(missing)} required for {task!r}; "
            f"it has {ds.column_names}"
        )
    if len(ds) == 0:
        raise DataError(f"dataset {name!r} is empty")
    return ds


def preview(cfg: RunConfig, rows: int = 2) -> list[dict[str, Any]]:
    train, _ = load_splits(cfg)
    return [train[i] for i in range(min(rows, len(train)))]

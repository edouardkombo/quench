from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from quench.data.templates import PromptTemplate
from quench.errors import DataError

Row = dict[str, Any]

TASK_FOR_METHOD = {
    "sft": "sft",
    "grpo": "grpo",
    "dpo": "preference",
    "orpo": "preference",
    "kto": "kto",
}

REQUIRED_COLUMNS = {
    "sft": {"prompt", "completion"},
    "grpo": {"prompt", "answer"},
    "preference": {"prompt", "chosen", "rejected"},
    "kto": {"prompt", "completion", "label"},
}

MATH_SYSTEM = (
    "You are a math expert. Solve the problem step by step inside <reasoning> tags, "
    "then give the final number inside <answer> tags."
)


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    task: str
    hf_id: str
    subset: str | None
    split: str
    format: Callable[[Row], Row]
    description: str


_REGISTRY: dict[str, DatasetSpec] = {}


def _add(spec: DatasetSpec) -> None:
    _REGISTRY[spec.name] = spec


def available() -> list[DatasetSpec]:
    return sorted(_REGISTRY.values(), key=lambda s: (s.task, s.name))


def get(name: str) -> DatasetSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise DataError(
            f"unknown dataset {name!r}. Built-in: {', '.join(sorted(_REGISTRY))}. "
            "Use 'json:<path>' for your own JSON/JSONL file."
        ) from None


def _pair(
    template: PromptTemplate, user_fields: Callable[[Row], Row], answer: Callable[[Row], str]
) -> Callable[[Row], Row]:
    def fmt(row: Row) -> Row:
        return {
            "prompt": template.render(user_fields(row)),
            "completion": [{"role": "assistant", "content": answer(row)}],
        }

    return fmt


def _arc_choices(row: Row) -> Row:
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    block = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts, strict=True))
    return {"question": row["question"], "choices": block}


def _trivia_fields(row: Row) -> Row:
    contexts = row.get("search_results", {}).get("search_context", [])
    return {"question": row["question"], "context": contexts[0] if contexts else ""}


def _first_answer(raw: Any) -> str:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        raw = parsed
    if isinstance(raw, list):
        if not raw:
            raise DataError("row has an empty answer list")
        return str(raw[0])
    return str(raw)


def _gsm8k(row: Row) -> Row:
    match = re.search(r"####\s*(.+)", row["answer"])
    return {
        "prompt": [
            {"role": "system", "content": MATH_SYSTEM},
            {"role": "user", "content": row["question"]},
        ],
        "answer": match.group(1).strip().replace(",", "") if match else row["answer"].strip(),
    }


def _ultrafeedback(row: Row) -> Row:
    return {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "chosen": [row["chosen"][-1]],
        "rejected": [row["rejected"][-1]],
    }


def _passthrough_kto(row: Row) -> Row:
    return {"prompt": row["prompt"], "completion": row["completion"], "label": bool(row["label"])}


_ARC = PromptTemplate(
    "You are a science reasoning expert. Evaluate each choice and give the correct letter.",
    "Question: {question}\nChoices:\n{choices}\n\nThink step by step and answer with the letter.",
)
_TRIVIA = PromptTemplate(
    "You are a trivia expert. Answer accurately and concisely using the provided context.",
    "Question: {question}\nContext: {context}",
)
_EARNINGS = PromptTemplate(
    "You are a financial analyst. Answer from the earnings call transcript only.",
    "Context: {transcript}\n\nQuestion: {question}",
)
_POPQA = PromptTemplate(
    "You are a knowledgeable assistant. Answer factual questions concisely.", "Question: {question}"
)
_FACTSCORE = PromptTemplate(
    "You are a factual assistant. Only state facts you are confident are true.", "{input}"
)

_add(
    DatasetSpec(
        "arc",
        "sft",
        "allenai/ai2_arc",
        "ARC-Challenge",
        "train",
        _pair(_ARC, _arc_choices, lambda r: str(r["answerKey"])),
        "Grade-school science multiple choice",
    )
)
_add(
    DatasetSpec(
        "triviaqa",
        "sft",
        "mandarjoshi/trivia_qa",
        "rc",
        "train",
        _pair(_TRIVIA, _trivia_fields, lambda r: str(r["answer"]["value"])),
        "Open-domain trivia with retrieved context",
    )
)
_add(
    DatasetSpec(
        "earnings_call",
        "sft",
        "lamini/earnings-calls-qa",
        None,
        "train",
        _pair(_EARNINGS, lambda r: r, lambda r: str(r["answer"])),
        "Question answering over earnings call transcripts",
    )
)
_add(
    DatasetSpec(
        "popqa",
        "sft",
        "akariasai/PopQA",
        None,
        "test",
        _pair(_POPQA, lambda r: r, lambda r: _first_answer(r["possible_answers"])),
        "Entity-centric factoid questions",
    )
)
_add(
    DatasetSpec(
        "factscore",
        "sft",
        "awinml/factscore_unlabelled_alpaca_13b_retrieval",
        None,
        "train",
        _pair(_FACTSCORE, lambda r: r, lambda r: str(r["output"])),
        "Biography generation",
    )
)
_add(
    DatasetSpec(
        "gsm8k",
        "grpo",
        "openai/gsm8k",
        "main",
        "train",
        _gsm8k,
        "Grade-school math with verifiable numeric answers",
    )
)
_add(
    DatasetSpec(
        "ultrafeedback",
        "preference",
        "HuggingFaceH4/ultrafeedback_binarized",
        None,
        "train_prefs",
        _ultrafeedback,
        "Binarised GPT-4 preference pairs",
    )
)
_add(
    DatasetSpec(
        "kto_mix",
        "kto",
        "trl-lib/kto-mix-14k",
        None,
        "train",
        _passthrough_kto,
        "Unpaired desirable / undesirable completions",
    )
)

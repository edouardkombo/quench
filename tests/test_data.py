import pytest

from quench.data import available, get
from quench.data.registry import REQUIRED_COLUMNS
from quench.data.templates import PromptTemplate
from quench.errors import DataError


def test_template_leaves_foreign_braces_alone():
    t = PromptTemplate("sys", "Solve {question} given {x: int} and {{literal}}")
    out = t.render({"question": "2+2"})
    assert out[1]["content"] == "Solve 2+2 given {x: int} and {{literal}}"
    assert out[0] == {"role": "system", "content": "sys"}


def test_template_reports_missing_columns():
    with pytest.raises(DataError, match="question"):
        PromptTemplate("", "{question}").render({})


def test_template_without_system_prompt():
    assert PromptTemplate("", "hi").render({}) == [{"role": "user", "content": "hi"}]


def test_arc_formatter_does_not_mutate_input():
    row = {
        "question": "Which is a plant?",
        "choices": {"label": ["A", "B"], "text": ["Oak", "Rock"]},
        "answerKey": "A",
    }
    snapshot = repr(row)
    out = get("arc").format(row)
    assert repr(row) == snapshot
    assert "A. Oak\nB. Rock" in out["prompt"][1]["content"]
    assert out["completion"] == [{"role": "assistant", "content": "A"}]


def test_triviaqa_handles_missing_context():
    row = {"question": "q", "answer": {"value": "v"}, "search_results": {"search_context": []}}
    out = get("triviaqa").format(row)
    assert out["completion"][0]["content"] == "v"
    assert "Context: " in out["prompt"][1]["content"]


def test_popqa_uses_a_clean_answer_not_a_python_repr():
    row = {"question": "Who?", "possible_answers": '["Ada Lovelace", "Lovelace"]'}
    out = get("popqa").format(row)
    assert out["completion"][0]["content"] == "Ada Lovelace"


def test_popqa_rejects_empty_answers():
    with pytest.raises(DataError):
        get("popqa").format({"question": "Who?", "possible_answers": []})


def test_gsm8k_extracts_numeric_answer():
    out = get("gsm8k").format({"question": "q", "answer": "work...\n#### 1,234"})
    assert out["answer"] == "1234"
    assert out["prompt"][0]["role"] == "system"


def test_ultrafeedback_keeps_final_assistant_turns():
    row = {
        "prompt": "hi",
        "chosen": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "good"}],
        "rejected": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "bad"}],
    }
    out = get("ultrafeedback").format(row)
    assert out["chosen"] == [{"role": "assistant", "content": "good"}]
    assert out["rejected"] == [{"role": "assistant", "content": "bad"}]
    assert out["prompt"] == [{"role": "user", "content": "hi"}]


def test_unknown_dataset_lists_options():
    with pytest.raises(DataError, match="gsm8k"):
        get("nope")


def test_every_dataset_has_a_known_task():
    for spec in available():
        assert spec.task in REQUIRED_COLUMNS

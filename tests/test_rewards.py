import pytest

from quench import rewards
from quench.config import RewardSpec
from quench.errors import RewardError
from quench.rewards.numbers import extract_answer, numbers_equal, parse_number


def chat(text):
    return [{"role": "assistant", "content": text}]


def score(name, texts, params=None, **columns):
    fn = rewards.build(RewardSpec(name=name, params=params or {}))
    return fn(prompts=[None] * len(texts), completions=[chat(t) for t in texts], **columns)


@pytest.mark.parametrize(
    ("guess", "truth", "expected"),
    [
        ("18", "18", True),
        ("18.0", "18", True),
        ("1,000", "1000", True),
        ("$1,250.50", "1250.5", True),
        ("-3", "-3.0", True),
        ("1/2", "0.5", True),
        ("50%", "50", True),
        ("3.", "3", True),
        ("19", "18", False),
        ("1e2", "100", True),
        ("abc", "abc", True),
        ("abc", "abd", False),
        ("1/0", "1", False),
    ],
)
def test_numbers_equal(guess, truth, expected):
    assert numbers_equal(guess, truth) is expected


@pytest.mark.parametrize("raw", ["nan", "inf", "1e999999", "", "--3", "1.2.3"])
def test_parse_number_rejects_garbage(raw):
    assert parse_number(raw) is None


def test_extract_prefers_last_tag():
    assert extract_answer("<answer>1</answer> wait <answer>2</answer>") == "2"


def test_extract_fallbacks():
    assert extract_answer("so #### 42") == "42"
    assert extract_answer(r"thus \boxed{7}") == "7"
    assert extract_answer("no answer here") is None
    assert extract_answer("#### 42", allow_hash=False) is None


def test_correctness_gives_no_partial_credit():
    out = score(
        "answer_correctness",
        ["<answer>100</answer>", "<answer>101</answer>", "<answer>100.0</answer>", "100"],
        answer=["100", "100", "100", "100"],
    )
    assert out == [1.0, 0.0, 1.0, 0.0]


def test_correctness_needs_reference_column():
    with pytest.raises(RewardError, match="answer"):
        score("answer_correctness", ["x"])


def test_correctness_checks_row_count():
    with pytest.raises(RewardError, match="rows"):
        score("answer_correctness", ["x", "y"], answer=["1"])


def test_plain_string_completions_work():
    fn = rewards.build(RewardSpec(name="reasoning_tags"))
    out = fn(prompts=[""], completions=["<reasoning>a</reasoning><answer>1</answer>"])
    assert out == [1.0]


def test_unreadable_completion():
    fn = rewards.build(RewardSpec(name="reasoning_tags"))
    with pytest.raises(RewardError):
        fn(prompts=[""], completions=[42])


def test_reasoning_tags_counts_exactly_once():
    out = score(
        "reasoning_tags",
        [
            "<reasoning>a</reasoning><answer>1</answer>",
            "<reasoning>a</reasoning>",
            "<answer>1</answer><answer>2</answer>",
            "",
        ],
    )
    assert out == [1.0, 0.5, 0.0, 0.0]


def test_think_answer_is_all_or_nothing():
    out = score(
        "think_answer_format",
        ["<think>x</think>\n<answer>1</answer>", "<think>x</think><answer>1</answer> extra"],
    )
    assert out == [1.0, 0.0]


def test_step_format_and_multiline_cap_at_one():
    steps = "Step 1: a\nStep 2: b\n3. c\n- d\n- e\n- f"
    assert score("step_format", [steps, "nothing", "1. only"]) == [1.0, 0.0, pytest.approx(1 / 3)]
    assert score("multiline", ["a\nb\n\nc\nd\ne\nf", "a"]) == [1.0, 0.2]


def test_step_format_ignores_bold_text_and_decimals():
    text = "**Answer**\n3.14 is pi\n---\n*emphasis*\n1. real step\n- real bullet\nStep 3: real"
    assert score("step_format", [text], params={"min_steps": 3}) == [1.0]
    assert score("step_format", ["**Answer**\n3.14 is pi\n---"], params={"min_steps": 3}) == [0.0]


def test_length_cap():
    out = score("length_cap", ["x" * 10, "x" * 150, "x" * 1000], params={"max_chars": 100})
    assert out == [0.0, pytest.approx(-0.5), -1.0]


def test_reward_functions_have_trl_friendly_names():
    for name in ("answer_correctness", "reasoning_tags", "step_format", "multiline", "length_cap"):
        assert rewards.build(RewardSpec(name=name)).__name__ == name


def test_unknown_reward_suggests():
    with pytest.raises(RewardError, match="answer_correctness"):
        rewards.build(RewardSpec(name="answer_correctnes"))


def test_unknown_param_is_reported():
    with pytest.raises(RewardError, match="min_steps"):
        rewards.build(RewardSpec(name="step_format", params={"min_step": 2}))


def test_custom_registration():
    @rewards.register("always_one")
    def _factory():
        def fn(prompts, completions, **kwargs):
            return [1.0] * len(completions)

        fn.__name__ = "always_one"
        return fn

    assert "always_one" in rewards.available()
    assert score("always_one", ["a", "b"]) == [1.0, 1.0]
    with pytest.raises(RewardError, match="already"):
        rewards.register("always_one")(_factory)

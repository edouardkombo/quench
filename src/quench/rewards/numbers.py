from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_HASH_ANSWER = re.compile(r"####\s*(.+)")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_FRACTION = re.compile(r"^(-?[\d.]+)\s*/\s*(-?[\d.]+)$")
_STRIP = str.maketrans("", "", "$,€£ \u00a0")


def extract_answer(text: str, *, allow_hash: bool = True, allow_boxed: bool = True) -> str | None:
    """Return the last explicit answer in ``text``, preferring ``<answer>`` tags."""
    tagged = _ANSWER_TAG.findall(text)
    if tagged:
        return str(tagged[-1]).strip()
    if allow_boxed:
        boxed = _BOXED.findall(text)
        if boxed:
            return str(boxed[-1]).strip()
    if allow_hash:
        hashed = _HASH_ANSWER.findall(text)
        if hashed:
            return str(hashed[-1]).strip()
    return None


def parse_number(raw: str) -> Fraction | None:
    """Parse integers, decimals, percentages and simple fractions exactly."""
    s = raw.strip().translate(_STRIP).rstrip(".")
    if s.endswith("%"):
        s = s[:-1]
    if not s:
        return None
    frac = _FRACTION.match(s)
    if frac:
        num, den = _decimal(frac.group(1)), _decimal(frac.group(2))
        if num is None or den is None or den == 0:
            return None
        return num / den
    return _decimal(s)


def _decimal(s: str) -> Fraction | None:
    if not re.fullmatch(r"-?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", s):
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if not d.is_finite() or abs(d.adjusted()) > 40:
        return None
    return Fraction(d)


def numbers_equal(guess: str, truth: str) -> bool:
    a, b = parse_number(guess), parse_number(truth)
    if a is None or b is None:
        return guess.strip() == truth.strip()
    return a == b

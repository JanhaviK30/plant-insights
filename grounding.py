"""Check that a model's answer only uses numbers and plants found in the data it was given.

A prompt can ask a small model not to calculate; only code can verify it. A number is
accepted if it equals a number in the data, or is that number rounded to fewer decimals.

Known limits (documented in the README): this does not detect a real number attached to
the wrong plant or metric, a flipped sign ("rose" vs "fell"), or quantities written as
words ("twice as much").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

_NUMBER = re.compile(r"(?<![A-Za-z_\d.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:#+\s*)?\d{1,2}[.)]\s+")
_PERIOD = re.compile(r"\b((?:19|20)\d{2})-(?:0[1-9]|1[0-2]|Q[1-4])(?:-\d{2})?\b")


# The fixed scale of the composite score is not a data claim.
_SCORE_SCALE = re.compile(r"(?:out of|/)\s*100\b(?![.,]\d|\s*%)|\b0\s*(?:-|–|to)\s*100\b(?!\s*%)")


def _numbers_in(text: str) -> Iterable[tuple[str, float, int]]:
    # "2025-07" is a date: keep the year, don't treat the month as a quantity.
    text = _PERIOD.sub(r"\1", text)
    for match in _NUMBER.finditer(text):
        whole, fraction = match.group(1), match.group(2) or ""
        yield (
            match.group(0),
            float(whole.replace(",", "") + fraction),
            max(len(fraction) - 1, 0),
        )


def allowed_numbers(data) -> set[float]:
    """Collect every number in a JSON-like structure (signs ignored)."""
    found: set[float] = set()

    def walk(item) -> None:
        if isinstance(item, bool) or item is None:
            return
        if isinstance(item, (int, float)):
            found.add(abs(float(item)))
        elif isinstance(item, str):
            found.update(value for _, value, _ in _numbers_in(item))
        elif isinstance(item, dict):
            for key, value in item.items():
                walk(str(key))
                walk(value)
        else:
            for value in item:
                walk(value)

    walk(data)
    return found


def _strings_in(data) -> Iterable[str]:
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for key, value in data.items():
            yield str(key)
            yield from _strings_in(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from _strings_in(value)


def check_answer(answer: str, data, plant_names: Sequence[str] = ()) -> list[str]:
    """Return the unsupported items in ``answer``. An empty list means it passed."""
    allowed = allowed_numbers(data)
    problems = []
    claims = _SCORE_SCALE.sub("", _LIST_MARKER.sub("", answer))
    for token, value, decimals in _numbers_in(claims):
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(value - candidate) <= tolerance for candidate in allowed):
            problems.append(token)

    source = " ".join(_strings_in(data)).lower()
    lowered = answer.lower()
    for name in plant_names:
        if re.search(rf"\b{re.escape(name.lower())}\b", lowered) and name.lower() not in source:
            problems.append(name)
    return list(dict.fromkeys(problems))

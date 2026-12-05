"""Checks on an answer before anyone relies on it.

The agent is told to cite and never to invent numbers; these checks verify that
it did. They work on plain text, so they apply to any model or framework.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .search import indicator_codes

_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
_CITE = re.compile(r"section\s+\d(?:\.[a-k])?", re.I)
_REFUSAL = re.compile(r"not covered in the official SDG 4 metadata|only cover indicator definitions", re.I)
# Numbers that are structure, not claims: years, ISCED levels, indicator and section numbers.
_YEAR = re.compile(r"^(19|20)\d{2}$")


@dataclass
class Report:
    cited: bool
    refused: bool
    indicators: list[str]
    ungrounded_numbers: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (self.cited or self.refused) and not self.ungrounded_numbers


def _numbers(text: str) -> list[str]:
    text = re.sub(r"\b4\.(?:[1-7]|[abc])\.\d\b", " ", text)          # indicator codes
    text = re.sub(r"section\s+\d(?:\.[a-k])?", " ", text, flags=re.I)  # citations
    text = re.sub(r"https?://\S+", " ", text)                         # links
    out = []
    for n in _NUMBER.findall(text):
        n = re.sub(r"[,\s]", "", n)
        if _YEAR.match(n) or len(n) == 1:
            continue
        out.append(n)
    return out


def check(answer: str, sources: list[str]) -> Report:
    """``sources``: text of every passage the agent retrieved for this answer."""
    pool = " ".join(sources)
    pool_numbers = set(_numbers(pool)) | {re.sub(r"[,\s]", "", n) for n in _NUMBER.findall(pool)}
    return Report(
        cited=bool(_CITE.search(answer)),
        refused=bool(_REFUSAL.search(answer)),
        indicators=sorted(set(indicator_codes(answer))),
        ungrounded_numbers=[n for n in _numbers(answer) if n not in pool_numbers],
    )

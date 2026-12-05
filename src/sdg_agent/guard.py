"""Checks on an answer before anyone relies on it.

The agent is told to cite and never to invent numbers; these checks verify that
it did. They work on plain text, so they apply to any model or framework.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .search import indicator_codes

_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
_IND = r"4\.(?:[1-7]|[abc])\.\d"
_SEC = r"\d(?:\.[a-k])?"
# "SDG metadata 4.1.2, section 4.c" or "section 4.c of the 4.1.2 metadata"
_GAP = r"(?:(?!section|4\.[1-7abc]\.\d)[^\n]){0,40}?"  # no second citation inside the gap
_CITE_FWD = re.compile(rf"({_IND})\b{_GAP}\bsection\s+({_SEC})\b", re.I)
_CITE_REV = re.compile(rf"\bsection\s+({_SEC})\b{_GAP}\b({_IND})\b", re.I)
_REFUSAL = re.compile(
    r"not covered in the (?:official )?SDG 4 metadata|only cover indicator definitions|"
    r"(?:does not|doesn't|do not|don't) (?:provide|give|include|cover) (?:country|regional|global|specific) (?:data )?values",
    re.I,
)
_YEAR = re.compile(r"^(19|20)\d{2}$")


@dataclass
class Report:
    cited: bool
    refused: bool
    indicators: list[str]
    citations: list[tuple[str, str]] = field(default_factory=list)
    unsupported_citations: list[tuple[str, str]] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return ((self.cited or self.refused) and not self.ungrounded_numbers
                and not self.unsupported_citations)


def normalise(text: str) -> str:
    """Lower-case, plain hyphens, no markdown emphasis, single spaces."""
    text = re.sub(r"[‐-―−]", "-", text)
    text = re.sub(r"[*`_]+", "", text)
    return " ".join(text.split()).lower()


def citations(answer: str) -> list[tuple[str, str]]:
    pairs = [(i.lower(), s.lower()) for i, s in _CITE_FWD.findall(answer)]
    pairs += [(i.lower(), s.lower()) for s, i in _CITE_REV.findall(answer)]
    return list(dict.fromkeys(pairs))


def numbers(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", text)                  # markdown links
    text = re.sub(r"https?://\S+|\S+\.pdf\b", " ", text)                # links and file names
    text = re.sub(rf"\b{_IND}\b", " ", text)                           # indicator codes
    text = re.sub(rf"\bsections?\s+{_SEC}\b", " ", text, flags=re.I)   # citations
    text = re.sub(r"\b\d\.[a-k]\b", " ", text)                         # bare section numbers
    out = []
    for n in _NUMBER.findall(text):
        n = n.replace(",", "")
        if _YEAR.match(n) or len(n) == 1:
            continue
        out.append(n)
    return out


def check(answer: str, sources: list[str], retrieved: list[tuple[str, str]] | None = None) -> Report:
    """``sources``: text of every passage the agent retrieved for this answer;
    ``retrieved``: their (indicator, section) keys, to verify each citation."""
    pool = " ".join(sources)
    pool_numbers = {n.replace(",", "") for n in _NUMBER.findall(pool)}
    cites = citations(answer)
    seen = set(retrieved or [])
    return Report(
        cited=bool(cites),
        refused=bool(_REFUSAL.search(answer)),
        indicators=sorted(set(indicator_codes(answer))),
        citations=cites,
        unsupported_citations=[c for c in cites if retrieved is not None and c not in seen],
        ungrounded_numbers=[n for n in numbers(answer) if n not in pool_numbers],
    )

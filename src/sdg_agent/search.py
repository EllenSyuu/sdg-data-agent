"""BM25 search over metadata passages, with indicator-code awareness.

No embeddings and no network: results are deterministic, so retrieval quality
can be measured exactly and regressions show up in tests.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import INDICATORS, Section, passages

_WORD = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_CODE = re.compile(r"\b4\.(?:[1-7]|[abc])\.1\b|\b4\.[1-7]\.2\b", re.I)
_STOP = set(
    "a an and are as at be by for from how in is it its of on or that the this to was what when where "
    "which who why with does do indicator indicators sdg metadata".split()
)
# Section titles users ask about in their own words.
_SECTION_HINTS = {
    "custodian": "0.g", "responsible": "0.g", "agency": "0.g", "agencies": "0.g",
    "formula": "4.c", "computed": "4.c", "calculated": "4.c", "computation": "4.c", "calculate": "4.c",
    "definition": "2.a", "defined": "2.a", "define": "2.a", "concept": "2.a", "concepts": "2.a",
    "unit": "2.b", "limitation": "4.b", "limitations": "4.b", "missing": "4.f", "imputation": "4.f",
    "imputed": "4.f", "regional": "4.g", "aggregate": "4.g", "aggregates": "4.g",
    "disaggregation": "5", "disaggregated": "5", "availability": "5", "series": "0.d",
    "sources": "3.a", "source": "3.a", "collected": "3.b", "collection": "3.b", "release": "3.d",
    "rationale": "4.a", "measure": "2.a", "measures": "2.a", "meaning": "2.a", "mean": "2.a", "comparability": "6", "classification": "2.c", "isced": "2.c",
}


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def indicator_codes(text: str) -> list[str]:
    return [c.lower() for c in _CODE.findall(text) if c.lower() in INDICATORS]


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float


class Index:
    def __init__(self, sections: list[Section], k1: float = 1.4, b: float = 0.75):
        self.docs = passages(sections)
        self.k1, self.b = k1, b
        self._tf = [Counter(tokens(f"{d.title} {d.text}")) for d in self.docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df = Counter(t for tf in self._tf for t in tf)
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._bonus = max(self._idf.values(), default=1.0)  # worth one rare-term match
        self._names = {d.indicator: set(tokens(d.text)) for d in self.docs if d.number == "0.c"}

    def _name_tokens(self, indicator: str) -> set[str]:
        return self._names.get(indicator, set())

    def _bm25(self, i: int, query: list[str]) -> float:
        tf, dl, s = self._tf[i], self._len[i], 0.0
        for t in query:
            f = tf.get(t)
            if f:
                s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avg))
        return s

    def search(self, query: str, k: int = 5, indicator: str | None = None,
               structured: bool = True) -> list[Hit]:
        """BM25 over passages.

        With ``structured`` (default), two uses of the metadata template:
        words that only restate the indicator's name are dropped once the
        indicator is known (they match its title sections and nothing else
        useful), and words that name a template section ("custodian",
        "formula", ...) add a fixed bonus to that section.
        """
        q = tokens(query)
        wanted = [indicator.lower()] if indicator else indicator_codes(query)
        hint = {_SECTION_HINTS[t] for t in q if t in _SECTION_HINTS} if structured else set()
        if structured and len(wanted) == 1:
            name = self._name_tokens(wanted[0])
            rest = [t for t in q if t not in name or t in _SECTION_HINTS]
            q = rest or q
        hits = []
        for i, d in enumerate(self.docs):
            if wanted and d.indicator not in wanted:
                continue
            s = self._bm25(i, q)
            if d.number in hint:
                s += self._bonus
            if s > 0:
                hits.append(Hit(d, s))
        if not hits and structured:
            return self.search(query, k, indicator, structured=False)
        hits.sort(key=lambda h: -h.score)
        # One passage per (indicator, section) keeps the top-k diverse.
        seen, out = set(), []
        for h in hits:
            key = (h.section.indicator, h.section.number)
            if key not in seen:
                seen.add(key)
                out.append(h)
            if len(out) == k:
                break
        return out

    def section(self, indicator: str, number: str) -> list[Section]:
        number = number.rstrip(".")
        return [d for d in self.docs if d.indicator == indicator and d.number == number]

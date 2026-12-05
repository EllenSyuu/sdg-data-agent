"""Evaluation: retrieval (offline, exact) and end-to-end answers (needs a model).

Scoring is rule-based and reproducible, not LLM-as-judge:

* fact recall: each expected fact is a group of accepted phrasings taken from the
  source text; a group counts when any phrasing appears in the answer.
* correct: all facts present and the right indicator cited (answerable questions),
  or a refusal with no numbers (questions the metadata cannot answer).
* fabricated numbers: numbers in an answer that appear in none of the passages the
  agent retrieved (see ``guard``).

Proportions are reported with Wilson 95% intervals, since n is small.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .search import Index

DEFAULT_QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "questions.json"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)]}


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- retrieval

def has_facts(text: str, facts: list[list[str]]) -> bool:
    low = " ".join(text.split()).lower()
    return all(any(a.lower() in low for a in group) for group in facts)


def evaluate_retrieval(index: Index, questions: list[dict], k: int = 4, structured: bool = True) -> dict:
    rows, ranks = [], []
    for q in questions:
        if q.get("refuse"):
            continue
        hits = index.search(q["question"], k=k, structured=structured)
        keys = [(h.section.indicator, h.section.number) for h in hits]
        target = (q["indicator"], q["section"])
        # A hit counts if its passage contains every expected fact (the answer is
        # in front of the model), whichever template section it comes from.
        rank = next((i + 1 for i, h in enumerate(hits) if has_facts(h.section.text, q["facts"])), None)
        ranks.append(rank)
        rows.append({"id": q["id"], "expected": f"{target[0]} {target[1]}", "rank": rank,
                     "top": [f"{a} {b}" for a, b in keys]})
    n = len(ranks)
    return {
        "hit@1": rate(sum(r == 1 for r in ranks), n),
        f"hit@{k}": rate(sum(r is not None for r in ranks), n),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3) if n else None,
        "indicator@1": rate(sum(bool(row["top"]) and row["top"][0].split()[0] == row["expected"].split()[0]
                                for row in rows), n),
        "rows": rows,
    }


# ---------------------------------------------------------------- answers

@dataclass
class Graded:
    id: str
    category: str
    correct: bool
    fact_recall: float
    cited_indicator: bool
    refused: bool
    fabricated: list[str]
    answer: str


def grade(q: dict, answer) -> Graded:
    text, rep = answer.text, answer.report
    low = text.lower()
    if q.get("refuse"):
        ok = rep.refused and not rep.ungrounded_numbers
        return Graded(q["id"], q["category"], ok, 1.0 if ok else 0.0, True, rep.refused,
                      rep.ungrounded_numbers, text)
    groups = q["facts"]
    found = sum(any(a.lower() in low for a in g) for g in groups)
    cited = q["indicator"] in rep.indicators
    recall = found / len(groups)
    return Graded(q["id"], q["category"], recall == 1 and cited and not rep.ungrounded_numbers,
                  recall, cited, rep.refused, rep.ungrounded_numbers, text)


def summarise(graded: list[Graded]) -> dict:
    n = len(graded)
    by_cat: dict[str, list[Graded]] = {}
    for g in graded:
        by_cat.setdefault(g.category, []).append(g)
    answerable = [g for g in graded if g.category != "refusal"]
    return {
        "accuracy": rate(sum(g.correct for g in graded), n),
        "mean_fact_recall": round(sum(g.fact_recall for g in answerable) / len(answerable), 3) if answerable else None,
        "citation_rate": rate(sum(g.cited_indicator for g in answerable), len(answerable)),
        "fabricated_number_rate": rate(sum(bool(g.fabricated) for g in graded), n),
        "by_category": {c: rate(sum(g.correct for g in gs), len(gs)) for c, gs in sorted(by_cat.items())},
    }


async def evaluate_agent(assistant, questions: list[dict], concurrency: int = 3) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            return grade(q, await assistant.ask(q["question"]))

    graded = await asyncio.gather(*(one(q) for q in questions))
    return {"summary": summarise(graded), "items": [asdict(g) for g in graded]}

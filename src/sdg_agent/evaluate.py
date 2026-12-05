"""Evaluation: retrieval (offline, exact) and end-to-end answers (needs a model).

Scoring is rule-based and reproducible, not LLM-as-judge:

* answer correct: every expected fact present (each fact is a group of accepted
  phrasings taken from the source text), the expected indicator cited, no
  unsupported number. For questions the metadata cannot answer: a refusal with
  no unsupported number.
* citation: present, names the expected indicator, and points to a section the
  agent actually retrieved.
* unsupported number: a figure in the answer found in no retrieved passage.
* error analysis: a wrong answer is *no tool call* (answered or refused without
  searching), a *retrieval miss* (searched, but no retrieved passage held the
  facts) or a *generation* error (the facts were retrieved but the answer was
  incomplete or added an unsupported number).

Proportions are reported with Wilson 95% intervals, since n is small.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .guard import normalise, numbers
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
    low = normalise(text)
    return all(any(normalise(a) in low for a in group) for group in facts)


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
    answerable: bool
    correct: bool
    facts_found: int
    facts_total: int
    cited: bool
    cited_expected_indicator: bool
    citations_supported: bool
    refused: bool
    unsupported_numbers: list[str]
    retrieval_had_facts: bool | None
    tool_calls: list[str]
    answer: str
    error: str | None = None


def grade(q: dict, answer) -> Graded:
    rep = answer.report
    text = normalise(answer.text)
    answerable = not q.get("refuse")
    supported = not rep.unsupported_citations
    if not answerable:
        ok = rep.refused and not rep.ungrounded_numbers
        return Graded(q["id"], q["category"], False, ok, 0, 0, rep.cited, False, supported,
                      rep.refused, rep.ungrounded_numbers, None, answer.tool_calls, answer.text)
    groups = q["facts"]
    found = sum(any(normalise(a) in text for a in g) for g in groups)
    cited_ind = q["indicator"] in {i for i, _ in rep.citations} or q["indicator"] in rep.indicators
    ok = found == len(groups) and cited_ind and not rep.ungrounded_numbers
    return Graded(q["id"], q["category"], True, ok, found, len(groups), rep.cited, cited_ind, supported,
                  rep.refused, rep.ungrounded_numbers, has_facts(" ".join(answer.sources), groups),
                  answer.tool_calls, answer.text)


def failed(q: dict, error: str) -> Graded:
    return Graded(q["id"], q["category"], not q.get("refuse"), False, 0, len(q.get("facts", [])),
                  False, False, True, False, [], None, [], "", error)


def summarise(graded: list[Graded]) -> dict:
    ans = [g for g in graded if g.answerable and not g.error]
    ref = [g for g in graded if not g.answerable and not g.error]
    done = ans + ref
    cited = [g for g in ans if g.cited]
    wrong = [g for g in ans if not g.correct]
    return {
        "n_questions": len(graded),
        "n_errors": sum(bool(g.error) for g in graded),
        "overall_accuracy": rate(sum(g.correct for g in done), len(done)),
        "answerable": {
            "answer_accuracy": rate(sum(g.correct for g in ans), len(ans)),
            "facts_complete": rate(sum(g.facts_found == g.facts_total for g in ans), len(ans)),
            "mean_fact_recall": round(sum(g.facts_found / g.facts_total for g in ans) / len(ans), 3) if ans else None,
            "citation_present": rate(len(cited), len(ans)),
            "citation_expected_indicator": rate(sum(g.cited_expected_indicator for g in ans), len(ans)),
            "citations_supported": rate(sum(g.citations_supported for g in cited), len(cited)),
            "false_refusal": rate(sum(g.refused for g in ans), len(ans)),
            "agent_retrieved_facts": rate(sum(bool(g.retrieval_had_facts) for g in ans), len(ans)),
            "wrong_no_tool_call": sum(not g.tool_calls for g in wrong),
            "wrong_retrieval_miss": sum(bool(g.tool_calls) and g.retrieval_had_facts is False for g in wrong),
            "wrong_generation": sum(bool(g.tool_calls) and g.retrieval_had_facts is True for g in wrong),
        },
        "refusal_questions": {
            "correct_refusal": rate(sum(g.correct for g in ref), len(ref)),
        },
        "unsupported_number_rate": rate(sum(bool(g.unsupported_numbers) for g in done), len(done)),
        "mean_tool_calls": round(sum(len(g.tool_calls) for g in done) / len(done), 2) if done else None,
        "by_category": {c: rate(sum(g.correct for g in done if g.category == c),
                                sum(g.category == c for g in done))
                        for c in sorted({g.category for g in done})},
    }


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__} {exc}".lower()
    return status in (429, 500, 502, 503, 504) or any(w in text for w in ("rate", "timeout", "timed out", "connection"))


async def evaluate_agent(assistant, questions: list[dict], pace: float = 0.0, retries: int = 2,
                         timeout: float = 120.0, on_item=None, max_consecutive_errors: int = 3) -> dict:
    """Questions run one at a time (independent agents) with an optional pause,
    to stay inside free-tier rate limits. A question that still fails is recorded
    as an error and counted apart from answers. After ``max_consecutive_errors``
    failures in a row the run stops; unrun questions are listed, not scored."""
    graded, streak = [], 0
    for q in questions:
        error = None
        for attempt in range(retries + 1):
            try:
                g = grade(q, await asyncio.wait_for(assistant.ask(q["question"]), timeout))
                error = None
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                if attempt == retries or not _retryable(exc):
                    break
                await asyncio.sleep(15 * (attempt + 1))
        if error:
            g = failed(q, error)
            streak += 1
        else:
            streak = 0
        graded.append(g)
        if on_item:
            on_item(g, graded)
        if streak >= max_consecutive_errors:
            break
        if pace:
            await asyncio.sleep(pace)
    done_ids = {g.id for g in graded}
    return {"summary": summarise(graded), "not_run": [q["id"] for q in questions if q["id"] not in done_ids],
            "items": [asdict(g) for g in graded]}


def rescore(result: dict, questions: list[dict]) -> dict:
    """Re-apply the current number rule to saved answers.

    The retrieved passages are not stored, so a number can only be *cleared* here
    (when the current rule no longer counts it, e.g. digits inside a file name),
    never newly flagged. Facts, citations and refusals are unchanged.
    """
    byid = {q["id"]: q for q in questions}
    items = []
    for it in result["items"]:
        it = dict(it)
        if not it.get("error"):
            current = set(numbers(it["answer"]))
            it["unsupported_numbers"] = [n for n in it["unsupported_numbers"] if n in current]
            q = byid[it["id"]]
            if q.get("refuse"):
                it["correct"] = it["refused"] and not it["unsupported_numbers"]
            else:
                it["correct"] = (it["facts_found"] == it["facts_total"] and it["cited_expected_indicator"]
                                 and not it["unsupported_numbers"])
        items.append(it)
    graded = [Graded(**it) for it in items]
    return {**result, "scoring": "rescored with the current number rule", "summary": summarise(graded),
            "items": items}

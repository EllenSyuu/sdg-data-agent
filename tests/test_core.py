import json
from pathlib import Path

import pytest

from sdg_agent import guard
from sdg_agent.corpus import INDICATORS, file_code, source_url, split_sections
from sdg_agent.evaluate import evaluate_retrieval, has_facts, wilson
from sdg_agent.search import indicator_codes

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ["0.a", "0.b", "0.c", "0.d", "0.e", "0.f", "0.g", "1.a", "2.a", "2.b", "2.c", "3.a", "3.b",
            "3.c", "3.d", "3.e", "3.f", "3.g", "4.a", "4.b", "4.c", "4.d", "4.e", "4.f", "4.g", "4.h",
            "4.i", "4.j", "4.k", "5", "6", "7"]


# ---- no corpus needed -------------------------------------------------------

def test_file_codes_follow_unsd_naming():
    assert file_code("4.1.1") == "04-01-01"
    assert file_code("4.a.1") == "04-0a-01"
    assert source_url("4.c.1").endswith("Metadata-04-0c-01.pdf")


def test_heading_parser_handles_brackets_wraps_and_page_breaks():
    text = (
        "0.g. International organisations(s) responsible for global monitoring\n(SDG_CUSTODIAN_AGENCIES)\n"
        "UNICEF\n\f\n4.b. Comment and limitations (REC_USE_LIM)\nOnly existence.\n"
        "4.f. Treatment of missing values (i) at country level and (ii) at regional level\n(IMPUTATION)\n"
        "Interpolate.\n4.g. Regional aggregations (REG_AGG)\n"
    )
    secs = split_sections("4.x.1", text)
    assert [(s.number, s.page) for s in secs] == [("0.g", 1), ("4.b", 2), ("4.f", 2)]
    assert secs[0].text == "UNICEF"
    assert "(i) at country level" in secs[2].title


def test_indicator_codes_in_text():
    assert indicator_codes("compare 4.1.2 with 4.a.1 and 4.9.9") == ["4.1.2", "4.a.1"]


def test_guard_separates_grounded_and_invented_numbers():
    src = ["the reference age group is 14-16 years; 140 countries for electricity"]
    ok = guard.check("140 countries (SDG metadata 4.a.1, section 5).", src)
    assert ok.ok and ok.indicators == ["4.a.1"]
    bad = guard.check("About 87.5% of schools (SDG metadata 4.a.1, section 5).", src)
    assert bad.ungrounded_numbers == ["87.5"]
    assert guard.check("This is not covered in the official SDG 4 metadata.", []).ok


def test_guard_ignores_years_codes_and_links():
    rep = guard.check("Since 2018, see SDG metadata 4.1.1 section 2.a, https://x.org/a-12.pdf", [])
    assert rep.ungrounded_numbers == []


def test_wilson_interval():
    lo, hi = wilson(12, 12)
    assert hi == 1.0 and 0.75 < lo < 0.76
    assert wilson(0, 0) == (0.0, 0.0)


@pytest.mark.parametrize("name", ["questions.json", "holdout.json"])
def test_eval_files_are_well_formed(name):
    qs = json.loads((ROOT / "eval" / name).read_text())
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        if q.get("refuse"):
            assert q["category"] == "refusal"
        else:
            assert q["indicator"] in INDICATORS and q["facts"]


# ---- need the parsed corpus ------------------------------------------------

def test_every_indicator_has_the_full_template(sections):
    by = {}
    for s in sections:
        by.setdefault(s.indicator, set()).add(s.number)
    assert set(by) == set(INDICATORS)
    for ind, nums in by.items():
        missing = [n for n in TEMPLATE if n not in nums]
        # 4.b.1 (OECD) leaves several template sections empty in the source PDF.
        assert not missing or ind == "4.b.1", (ind, missing)


@pytest.mark.parametrize("name", ["questions.json", "holdout.json"])
def test_answer_key_is_in_the_cited_source(sections, name):
    text = {(s.indicator, s.number): s.text for s in sections}
    for q in json.loads((ROOT / "eval" / name).read_text()):
        if not q.get("refuse"):
            assert has_facts(text[(q["indicator"], q["section"])], q["facts"]), q["id"]


def test_retrieval_does_not_regress(index):
    qs = json.loads((ROOT / "eval" / "holdout.json").read_text())
    r = evaluate_retrieval(index, qs)
    assert r["hit@1"]["rate"] >= 0.9
    dev = evaluate_retrieval(index, json.loads((ROOT / "eval" / "questions.json").read_text()))
    assert dev["hit@4"]["rate"] >= 0.9


def test_search_respects_indicator_filter(index):
    hits = index.search("definition", indicator="4.c.1")
    assert hits and all(h.section.indicator == "4.c.1" for h in hits)


def test_citations_parsed_in_both_orders_and_checked_against_retrieval():
    ans = "See SDG metadata 4.1.2, section 4.c Method, and section 2.a of the 4.1.2 metadata."
    assert guard.citations(ans) == [("4.1.2", "4.c"), ("4.1.2", "2.a")]
    rep = guard.check(ans, ["text"], retrieved=[("4.1.2", "4.c")])
    assert rep.unsupported_citations == [("4.1.2", "2.a")] and not rep.ok


def test_fact_matching_ignores_dashes_and_markdown():
    assert has_facts("aged **3–5 years** above", [["3-5 years"]])
    assert guard.normalise("A  `b`—c") == "a b-c"


def test_summary_keeps_errors_out_of_denominators():
    from sdg_agent.evaluate import failed, summarise, Graded
    ok = Graded("a", "custodian", True, True, 1, 1, True, True, True, False, [], True, ["search_metadata"], "x")
    miss = Graded("b", "method", True, False, 0, 1, True, True, True, False, [], False, ["search_metadata"], "y")
    ref = Graded("c", "refusal", False, True, 0, 0, False, False, True, True, [], None, [], "z")
    s = summarise([ok, miss, ref, failed({"id": "d", "category": "method", "facts": [["q"]]}, "RateLimitError")])
    assert s["n_errors"] == 1
    assert s["answerable"]["answer_accuracy"]["n"] == 2
    assert s["answerable"]["wrong_retrieval_miss"] == 1
    assert s["refusal_questions"]["correct_refusal"]["k"] == 1
    assert s["overall_accuracy"] == {"k": 2, "n": 3, "rate": 0.667, "ci95": s["overall_accuracy"]["ci95"]}


def test_failing_model_is_recorded_as_error_not_answer():
    import asyncio
    from sdg_agent.evaluate import evaluate_agent

    class Down:
        async def ask(self, q):
            raise RuntimeError("429 Too Many Requests")

    out = asyncio.run(evaluate_agent(Down(), [{"id": "a", "category": "refusal", "question": "q", "refuse": True}],
                                    retries=0))
    assert out["summary"]["n_errors"] == 1 and out["items"][0]["error"].startswith("RuntimeError")


def test_file_names_in_links_are_not_numeric_claims():
    ans = "See [Metadata-04-04-01.pdf](https://unstats.un.org/x/Metadata-04-04-01.pdf) and Metadata-04-0a-01.pdf"
    assert guard.check(ans, []).ungrounded_numbers == []


def test_rescore_only_clears_numbers():
    from sdg_agent.evaluate import rescore
    item = dict(id="a", category="custodian", answerable=True, correct=False, facts_found=1, facts_total=1,
                cited=True, cited_expected_indicator=True, citations_supported=True, refused=False,
                unsupported_numbers=["04", "87.5"], retrieval_had_facts=True, tool_calls=["search_metadata"],
                answer="ITU, about 87.5% ([Metadata-04-04-01.pdf](https://x/y.pdf))", error=None)
    out = rescore({"items": [item]}, [{"id": "a", "category": "custodian", "indicator": "4.4.1", "facts": [["ITU"]]}])
    assert out["items"][0]["unsupported_numbers"] == ["87.5"] and not out["items"][0]["correct"]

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

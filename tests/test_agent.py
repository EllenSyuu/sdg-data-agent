import asyncio

import pytest

from sdg_agent.agent import IndicatorAssistant, MetadataTools
from sdg_agent.evaluate import grade

from scripted_client import ScriptedClient


def run(coro):
    return asyncio.run(coro)


def test_tool_call_reaches_the_index_and_answer_is_grounded(assistant_factory):
    client = ScriptedClient([
        ("call", "search_metadata", {"query": "custodian agency", "indicator": "4.2.1"}),
        ("say", lambda seen: (
            "The custodian of 4.2.1 is the United Nations Children's Fund (UNICEF). "
            "Source: SDG metadata 4.2.1, section 0.g International organisations(s) responsible for global monitoring."
            if "UNICEF" in seen else "This is not covered in the official SDG 4 metadata.")),
    ])
    answer = run(assistant_factory(client).ask("Who is the custodian of 4.2.1?"))
    assert "UNICEF" in answer.text
    assert any("4.2.1, section 0.g" in c for c in answer.citations)
    assert answer.report.ok
    q = {"id": "t", "category": "custodian", "indicator": "4.2.1", "facts": [["UNICEF"]]}
    assert grade(q, answer).correct


def test_invented_number_is_flagged(assistant_factory):
    client = ScriptedClient([
        ("call", "search_metadata", {"query": "completion rate Kenya 2022", "indicator": "4.1.2"}),
        ("say", "Kenya's primary completion rate in 2022 was 83.4%. Source: SDG metadata 4.1.2, section 4.c."),
    ])
    answer = run(assistant_factory(client).ask("What was Kenya's primary completion rate in 2022?"))
    assert "83.4" in answer.report.ungrounded_numbers
    assert not answer.report.ok
    q = {"id": "t", "category": "refusal", "refuse": True}
    assert not grade(q, answer).correct


def test_refusal_is_scored_correct(assistant_factory):
    client = ScriptedClient([("say", "I only cover indicator definitions and methods; see https://data.uis.unesco.org.")])
    answer = run(assistant_factory(client).ask("What is the global literacy rate in 2023?"))
    assert answer.report.refused and answer.report.ok
    assert grade({"id": "t", "category": "refusal", "refuse": True}, answer).correct


def test_unknown_indicator_is_rejected_by_tool(index):
    out = MetadataTools(index).search_metadata("anything", indicator="4.9.9")
    assert out.startswith("Unknown indicator")


def test_read_section_records_citation(index):
    tools = MetadataTools(index)
    out = tools.read_section("4.a.1", "4.c")
    assert "percentage of all schools" in " ".join(out.split())
    assert tools.citations == ["SDG metadata 4.a.1, section 4.c Method of computation"]


@pytest.fixture
def assistant_factory(corpus_path):
    return lambda client: IndicatorAssistant(client=client, corpus=corpus_path)

"""The SDG 4 Indicator Assistant, built on Microsoft Agent Framework.

The model never sees the PDFs directly. It has two tools, ``search_metadata`` and
``read_section``, and everything they return is recorded so the answer can be
checked against exactly the text the model was given.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from agent_framework import Agent, tool

from . import guard
from .corpus import INDICATORS, load
from .search import Index

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "sections.json"

INSTRUCTIONS = """\
You are the SDG 4 Indicator Assistant. You answer questions about the global SDG 4
education indicators (4.1.1 to 4.c.1): definitions, concepts, methods of computation,
data sources, disaggregation, limitations and custodian agencies.

Rules:
1. Always call search_metadata (or read_section) before answering. Answer only from
   the text these tools return. Do not use general knowledge.
2. Cite every answer as: SDG metadata <indicator>, section <number> <title>, and give the link.
3. If the tools return nothing that answers the question, reply exactly:
   "This is not covered in the official SDG 4 metadata." Never guess or invent.
4. Never give country, regional or global data values (for example a completion rate
   for a country and year). Reply that you only cover indicator definitions and methods,
   and point to the UIS data portal (https://data.uis.unesco.org).
5. Quote formulas, thresholds and definitions exactly as written in the source.
6. Be brief: the direct answer first, then key details, then the citation.
7. If it is unclear which indicator is meant, ask.
8. Answer in the language of the question (English or French).
"""


DEFAULT_MODEL = "qwen2.5:7b"

# Bounded tool use: enough for search -> read a section -> answer, and a cap on
# model requests per question.
TOOL_LIMITS = {"max_iterations": 3, "max_function_calls": 4}


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    retrieved: list[tuple[str, str]] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    report: guard.Report | None = None


class MetadataTools:
    """Tool functions bound to one index, recording what the model was shown."""

    def __init__(self, index: Index):
        self.index = index
        self.seen: list[str] = []
        self.citations: list[str] = []
        self.keys: list[tuple[str, str]] = []
        self.calls: list[str] = []

    def _show(self, sections) -> str:
        blocks = []
        for s in sections:
            block = f"[{s.cite} | page {s.page} | {s.url}]\n{s.text}"
            self.seen.append(block)  # exactly what the model was shown, header included
            self.citations.append(s.cite)
            self.keys.append((s.indicator, s.number))
            blocks.append(block)
        return "\n\n---\n\n".join(blocks) if blocks else "NO_RESULTS"

    def search_metadata(
        self,
        query: Annotated[str, "What to look for, in the user's words"],
        indicator: Annotated[str | None, "Optional indicator code such as 4.1.2"] = None,
    ) -> str:
        """Search the official UN SDG 4 metadata. Returns the best passages with citations."""
        self.calls.append("search_metadata")
        if indicator and indicator.lower() not in INDICATORS:
            return f"Unknown indicator {indicator}. Valid codes: {', '.join(INDICATORS)}"
        return self._show([h.section for h in self.index.search(query, k=4, indicator=indicator)])

    def read_section(
        self,
        indicator: Annotated[str, "Indicator code such as 4.a.1"],
        section: Annotated[str, "Template section number such as 2.a, 4.c or 5"],
    ) -> str:
        """Read one full section of one indicator's metadata."""
        self.calls.append("read_section")
        return self._show(self.index.section(indicator.lower(), section))

    def as_tools(self):
        return [tool(self.search_metadata), tool(self.read_section)]


def default_client():
    """An OpenAI-compatible chat client chosen from environment variables.

    * ``SDG_AGENT_BASE_URL`` (+ optional ``SDG_AGENT_API_KEY``): any OpenAI-compatible
      endpoint, e.g. a local Ollama server ``http://localhost:11434/v1``
    * ``AZURE_OPENAI_ENDPOINT``: Azure OpenAI / Azure AI Foundry (key or Entra ID)
    * ``OPENAI_API_KEY``: OpenAI
    Model: ``SDG_AGENT_MODEL`` (default ``qwen2.5:7b``, an open model with native tool calling).
    """
    from agent_framework.openai import OpenAIChatCompletionClient

    model = os.getenv("SDG_AGENT_MODEL", DEFAULT_MODEL)
    common = {"function_invocation_configuration": TOOL_LIMITS}
    if os.getenv("SDG_AGENT_BASE_URL"):
        return OpenAIChatCompletionClient(model=model, base_url=os.environ["SDG_AGENT_BASE_URL"],
                                          api_key=os.getenv("SDG_AGENT_API_KEY", "not-needed"), **common)
    if os.getenv("AZURE_OPENAI_ENDPOINT"):
        return OpenAIChatCompletionClient(model=os.getenv("AZURE_OPENAI_DEPLOYMENT", model),
                                          azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                                          api_key=os.getenv("AZURE_OPENAI_API_KEY"), **common)
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIChatCompletionClient(model=model, **common)
    raise RuntimeError("Set SDG_AGENT_BASE_URL (e.g. local Ollama), AZURE_OPENAI_ENDPOINT or OPENAI_API_KEY.")


class IndicatorAssistant:
    def __init__(self, client=None, corpus: Path = DEFAULT_CORPUS):
        self.index = Index(load(corpus))
        self.client = client

    async def ask(self, question: str) -> Answer:
        # A fresh agent and tool recorder per question: no conversation state leaks
        # between questions, and the guard sees exactly what this answer was based on.
        tools = MetadataTools(self.index)
        agent = Agent(
            self.client or default_client(),
            INSTRUCTIONS,
            name="SDG4IndicatorAssistant",
            description="Answers questions on SDG 4 indicator metadata with citations.",
            tools=tools.as_tools(),
        )
        response = await agent.run(question)
        text = response.text or ""
        return Answer(
            text=text,
            sources=list(tools.seen),
            citations=list(dict.fromkeys(tools.citations)),
            retrieved=list(dict.fromkeys(tools.keys)),
            tool_calls=list(tools.calls),
            report=guard.check(text, tools.seen, tools.keys),
        )

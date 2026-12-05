# SDG 4 Indicator Assistant

An AI agent that answers questions about the twelve global **SDG 4 education indicators**
(4.1.1 to 4.c.1). It uses only the official UN metadata, cites the section of every answer,
and checks the answer before returning it. Built on
[Microsoft Agent Framework](https://github.com/microsoft/agent-framework).

People who work with education statistics keep asking the same questions: *Who is the
custodian of 4.2.1? Which age group goes into the completion rate? How is a parity index
computed?* The answers are in twelve metadata PDFs. A general-purpose chatbot will answer
fluently, and sometimes with a number it made up. This agent is built so that you can check
every answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/retrieval-dark.svg">
  <img alt="Share of questions whose answer passage is ranked first: plain BM25 6/25 and 6/12; template-aware search 20/25 and 12/12" src="docs/retrieval-light.svg" width="720">
</picture>

| Search | Development set (n = 25) | Held-out set (n = 12) |
|---|---|---|
| Plain BM25, hit@1 | 6/25 (24%, CI 12–43%) | 6/12 (50%, CI 25–75%) |
| Template-aware, hit@1 | 20/25 (80%, CI 61–91%) | **12/12 (100%, CI 76–100%)** |
| Template-aware, hit@4 | 24/25 (96%) | 12/12 (100%) |

Wilson 95% intervals. The held-out set was written after the search was tuned and was
run once.

## How it works

```
question ──► Agent (Microsoft Agent Framework) ──► answer ──► guard ──► answer + check report
                 │  tool calls                                  ▲
                 ▼                                              │ every passage the model saw
           search_metadata / read_section ──► section index ────┘
                                                  ▲
           12 UN SDG metadata PDFs ──► split by template section (0.a … 7), with page numbers
```

1. **A corpus you can cite.** Every UN metadata file follows the same harmonized template,
   for example `2.a Definition and concepts` and `4.c Method of computation`. The parser
   splits each PDF on those headings: 32 sections per indicator, with the page number of each.
   Headings that wrap onto a second line, contain brackets ("organisation(s)") or start a new
   page are covered by tests.
2. **Search that knows the template.** Plain BM25 keeps returning an indicator's title
   section, because users name the indicator in their question ("completion rate"). Once
   the indicator is known, the search drops the words that only repeat its name, and gives a
   bonus to the section a question asks about ("custodian" → 0.g, "formula" → 4.c). The
   chart above shows the effect.
3. **An agent with two tools.** `search_metadata` and `read_section` are plain Python
   functions that Agent Framework exposes to the model. The model never sees the PDFs
   directly, only what these tools return, and each tool call is recorded.
4. **A guard on every answer.** Before an answer is returned, it is checked for a
   citation, an explicit refusal where one is needed, and *ungrounded numbers*: any figure
   in the answer that does not appear in a passage the model actually retrieved. "Kenya's
   completion rate was 83.4%" is flagged, because no metadata passage contains 83.4.

The agent refuses country or regional data values by design. That is the job of the UIS
data portal, and a metadata assistant that answers them would be inventing numbers.

## Quick start

```bash
pip install -e ".[dev]"
sdg-agent fetch      # download the 12 PDFs from unstats.un.org, compare with the recorded hashes
sdg-agent build      # split them into citable sections
pytest -q            # offline: parser, search, guard, scorer, and agent runs with a scripted model

sdg-agent search "who is the custodian of 4.4.1"     # no model needed
sdg-agent eval --questions eval/holdout.json         # retrieval evaluation, no model needed
```

To run the agent itself, set one model provider and ask:

```bash
export GITHUB_TOKEN=...            # GitHub Models (free tier), default model openai/gpt-4.1-mini
# or: OPENAI_API_KEY=...   or: AZURE_OPENAI_ENDPOINT=... AZURE_OPENAI_DEPLOYMENT=...
sdg-agent ask "How is the completion rate in 4.1.2 computed?"
sdg-agent eval --agent --out results/agent.json
```

## Evaluation

`eval/questions.json` has 30 questions: custodians, definitions, methods, details, and 5
questions the metadata cannot answer, such as a country value or a budget, where the right
behaviour is to refuse. `eval/holdout.json` has 15 more. The expected answers are phrases
taken from the source text, and a test checks that every one of them appears in the
section it cites.

Scoring is rule-based and reproducible, with no model acting as judge:

| Metric | Definition |
|---|---|
| hit@k | the passage containing every expected fact is among the top k results |
| accuracy | all expected facts present, the right indicator cited, and no ungrounded numbers. On refusal questions: refused, with no numbers |
| fact recall | share of expected facts present in the answer |
| fabricated-number rate | share of answers containing a number found in none of the retrieved passages |

## Design choices

- **BM25 rather than embeddings.** The corpus is small (~380 sections) and highly
  structured. Lexical search is exact, deterministic and free to run, so retrieval can be
  tested in CI and regressions show up immediately.
- **Checks outside the model.** The guard works on plain text, so it applies to any model
  or framework, and its verdict does not depend on the model following its instructions.
- **Source documents are fetched, not committed.** `corpus/sources.json` records the URL
  and SHA-256 of each PDF. CI fetches them weekly, so an update by UN Statistics shows up
  as a changed hash.

## Limitations

- The question sets are small and written by one person, so the intervals are wide. The
  held-out result is encouraging, not conclusive.
- 4.b.1 (OECD) leaves several template sections empty in its source file, so the agent
  correctly has less to say about it.
- Formulas extracted from PDFs lose some typography (subscripts become plain text).

## Sources and licence

The metadata documents are published by the
[UN Statistics Division SDG indicator metadata repository](https://unstats.un.org/sdgs/metadata/)
and remain theirs. They are not redistributed here. Code is released under Apache-2.0.

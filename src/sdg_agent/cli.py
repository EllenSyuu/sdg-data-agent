"""Command line: ``sdg-agent fetch | build | search | ask | eval``."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import urllib.request
from dataclasses import asdict
from pathlib import Path

from . import corpus
from .evaluate import evaluate_agent, evaluate_retrieval, load_questions
from .search import Index

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "corpus" / "pdf"
SECTIONS = ROOT / "corpus" / "sections.json"
MANIFEST = ROOT / "corpus" / "sources.json"


def cmd_fetch(args) -> int:
    """Download the 12 PDFs from UN Statistics and compare with the recorded hashes."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    changed = 0
    for item in manifest["files"]:
        target = PDF_DIR / f"{item['indicator']}.pdf"
        if not target.exists() or args.force:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "sdg-data-agent"})
            with urllib.request.urlopen(req, timeout=60) as r:
                target.write_bytes(r.read())
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            changed += 1
            print(f"note: {item['indicator']} differs from the recorded version (UN may have updated it)")
        print(f"{item['indicator']}  {digest[:12]}  {item['url']}")
    if changed:
        print(f"{changed} file(s) changed upstream; rebuild and re-run the evaluation.")
    return 0


def cmd_build(args) -> int:
    data = corpus.build(PDF_DIR, SECTIONS)
    print(f"{len(data['sections'])} sections from {len(data['files'])} indicators -> {SECTIONS}")
    return 0


def cmd_search(args) -> int:
    for h in Index(corpus.load(SECTIONS)).search(args.query, k=args.k, indicator=args.indicator):
        print(f"{h.score:6.2f}  {h.section.cite} (p. {h.section.page})")
        print("        " + " ".join(h.section.text.split())[:160])
    return 0


def cmd_ask(args) -> int:
    from .agent import IndicatorAssistant

    answer = asyncio.run(IndicatorAssistant().ask(args.question))
    print(answer.text)
    rep = answer.report
    print(f"\n[check] cited={rep.cited} refused={rep.refused} ungrounded_numbers={rep.ungrounded_numbers}")
    return 0 if rep.ok else 1


def cmd_ping(args) -> int:
    """One minimal chat request to the configured endpoint. Fails unless a real chat
    completion (JSON with ``choices``) comes back; a retired service can still say 200."""
    import os
    import urllib.error

    from .agent import DEFAULT_MODEL

    base = os.environ["SDG_AGENT_BASE_URL"].rstrip("/")
    body = json.dumps({"model": os.getenv("SDG_AGENT_MODEL", DEFAULT_MODEL), "max_tokens": 5,
                       "messages": [{"role": "user", "content": "Reply with OK."}]}).encode()
    req = urllib.request.Request(f"{base}/chat/completions", data=body, method="POST", headers={
        "Authorization": f"Bearer {os.getenv('SDG_AGENT_API_KEY', 'not-needed')}",
        "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            status, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode()
    try:
        ok = status == 200 and "choices" in json.loads(text)
    except ValueError:
        ok = False
    print(status, "chat completion" if ok else "NOT a chat completion:", text[:200].replace("\n", " "))
    return 0 if ok else 1


def cmd_eval(args) -> int:
    questions = load_questions(Path(args.questions))
    if args.agent:
        import datetime
        import os

        from .agent import IndicatorAssistant

        questions = questions[: args.limit] if args.limit else questions
        meta = {
            "questions": Path(args.questions).name,
            "model": os.getenv("SDG_AGENT_MODEL", "qwen2.5:7b"),
            "endpoint": os.getenv("SDG_AGENT_PROVIDER", "OpenAI-compatible"),
            "date": datetime.date.today().isoformat(),
            "commit": os.getenv("GITHUB_SHA", "local")[:7],
        }

        def progress(g, graded):
            mark = "ERROR " + g.error if g.error else ("ok" if g.correct else "wrong")
            print(f"[{len(graded)}/{len(questions)}] {g.id} {mark}", flush=True)
            if args.out:  # keep partial results if the job is stopped
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(
                    {"run": meta, "partial": True, "items": [asdict(x) for x in graded]}, indent=1))

        result = asyncio.run(evaluate_agent(IndicatorAssistant(), questions, pace=args.pace, on_item=progress))
        result = {"run": meta, **result}
    else:
        index = Index(corpus.load(SECTIONS))
        result = {
            "bm25": evaluate_retrieval(index, questions, structured=False),
            "structured": evaluate_retrieval(index, questions, structured=True),
        }
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text if not args.out else f"written to {args.out}")
    return 0


def cmd_rescore(args) -> int:
    from .evaluate import rescore

    path = Path(args.results)
    data = json.loads(path.read_text())
    out = rescore(data, load_questions(ROOT / "eval" / ("questions.json" if "dev" in path.name else "holdout.json")))
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["summary"]["overall_accuracy"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sdg-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the UN SDG 4 metadata PDFs")
    f.add_argument("--force", action="store_true")
    sub.add_parser("build", help="split the PDFs into citable sections")
    s = sub.add_parser("search", help="search the metadata without a model")
    s.add_argument("query")
    s.add_argument("--indicator")
    s.add_argument("-k", type=int, default=5)
    sub.add_parser("ping", help="check that the model endpoint answers (one request)")
    rs = sub.add_parser("rescore", help="re-apply the current number rule to a saved agent run")
    rs.add_argument("results")
    a = sub.add_parser("ask", help="ask the agent (needs a model, see README)")
    a.add_argument("question")
    e = sub.add_parser("eval", help="evaluate retrieval (default) or the full agent (--agent)")
    e.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    e.add_argument("--agent", action="store_true")
    e.add_argument("--pace", type=float, default=0.0, help="seconds to wait between questions")
    e.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    e.add_argument("--out")
    args = p.parse_args(argv)
    return {"fetch": cmd_fetch, "build": cmd_build, "search": cmd_search,
            "ask": cmd_ask, "eval": cmd_eval, "ping": cmd_ping, "rescore": cmd_rescore}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

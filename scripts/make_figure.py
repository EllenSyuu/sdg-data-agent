"""Draw docs/retrieval-{light,dark}.svg from a fresh retrieval evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdg_agent.corpus import load  # noqa: E402
from sdg_agent.evaluate import evaluate_retrieval  # noqa: E402
from sdg_agent.search import Index  # noqa: E402

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", s1="#257de0", s2="#f47230"),
    "dark": dict(bg="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", s1="#338ced", s2="#e76624"),
}
SERIES = [("bm25", "Plain BM25", "s1"), ("structured", "Template-aware search", "s2")]


def results() -> list[tuple[str, dict]]:
    index = Index(load(ROOT / "corpus" / "sections.json"))
    out = []
    for name, label in [("questions.json", "Development set"), ("holdout.json", "Held-out set")]:
        qs = json.loads((ROOT / "eval" / name).read_text())
        res = {key: evaluate_retrieval(index, qs, structured=(key == "structured"))["hit@1"]
               for key, _, _ in SERIES}
        out.append((f"{label} (n = {res['bm25']['n']})", res))
    return out


def svg(data, t) -> str:
    W, H = 720, 380
    left, right, top, bottom = 64, 24, 92, 56
    pw, ph = W - left - right, H - top - bottom
    y = lambda v: top + ph * (1 - v)  # noqa: E731
    font = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{font}" role="img" aria-label="Share of questions whose answer passage is ranked first">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="{left}" y="30" font-size="17" font-weight="600" fill="{t["text"]}">'
         'Answer passage ranked first by search</text>',
         f'<text x="{left}" y="52" font-size="13" fill="{t["muted"]}">'
         'Share of answerable questions (hit@1), with Wilson 95% intervals. No model involved.</text>']
    # legend
    lx = left
    for _, name, key in SERIES:
        e.append(f'<rect x="{lx}" y="66" width="12" height="12" rx="3" fill="{t[key]}"/>')
        e.append(f'<text x="{lx + 18}" y="76.5" font-size="13" fill="{t["text"]}">{name}</text>')
        lx += 30 + 8 * len(name)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        e.append(f'<line x1="{left}" x2="{W - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                 f'stroke="{t["grid"]}" stroke-width="1"/>')
        e.append(f'<text x="{left - 10}" y="{y(v) + 4:.1f}" font-size="12" text-anchor="end" '
                 f'fill="{t["muted"]}">{int(v * 100)}%</text>')
    gw = pw / len(data)
    bw = 72
    for gi, (label, res) in enumerate(data):
        cx = left + gw * (gi + 0.5)
        for si, (key, _, col) in enumerate(SERIES):
            r = res[key]
            x = cx + (si - 1) * (bw + 2) + 1   # 2px surface gap between neighbouring bars
            top_y = y(r["rate"])
            h = top + ph - top_y
            rr = min(4, h)
            # rounded data end, square baseline
            e.append(f'<path d="M{x},{top + ph} V{top_y + rr:.1f} Q{x},{top_y:.1f} {x + rr},{top_y:.1f} '
                     f'H{x + bw - rr} Q{x + bw},{top_y:.1f} {x + bw},{top_y + rr:.1f} V{top + ph} Z" '
                     f'fill="{t[col]}"/>')
            lo, hi = r["ci95"]
            mx = x + bw / 2
            for a, b in ((y(lo), y(hi)),):
                e.append(f'<line x1="{mx}" x2="{mx}" y1="{a:.1f}" y2="{b:.1f}" stroke="{t["text"]}" stroke-width="1.5"/>')
            for v in (lo, hi):
                e.append(f'<line x1="{mx - 6}" x2="{mx + 6}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                         f'stroke="{t["text"]}" stroke-width="1.5"/>')
            label_y = min(y(hi), top_y) - 8
            e.append(f'<text x="{mx}" y="{label_y:.1f}" font-size="13" font-weight="600" text-anchor="middle" '
                     f'fill="{t["text"]}">{r["k"]}/{r["n"]}</text>')
        e.append(f'<text x="{cx}" y="{top + ph + 26}" font-size="13" text-anchor="middle" '
                 f'fill="{t["text"]}">{label}</text>')
    e.append(f'<line x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}" stroke="{t["muted"]}" stroke-width="1"/>')
    e.append("</svg>")
    return "\n".join(e)


AGENT_METRICS = [  # (label, getter) -> a Wilson-rated proportion where higher is better
    ("Answer correct", lambda s: s["answerable"]["answer_accuracy"]),
    ("Citation supported", lambda s: s["answerable"]["citations_supported"]),
    ("Correct refusal", lambda s: s["refusal_questions"]["correct_refusal"]),
    ("No unsupported number", lambda s: _complement(s["unsupported_number_rate"])),
]


def _complement(r: dict) -> dict:
    lo, hi = r["ci95"]
    return {"k": r["n"] - r["k"], "n": r["n"], "rate": round(1 - r["rate"], 3), "ci95": [round(1 - hi, 3), round(1 - lo, 3)]}


def agent_svg(runs: list[tuple[str, dict]], t) -> str:
    """Grouped bars: one group per metric, one bar per question set."""
    W, H = 760, 400
    left, right, top, bottom = 64, 24, 92, 60
    pw, ph = W - left - right, H - top - bottom
    y = lambda v: top + ph * (1 - v)  # noqa: E731
    font = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
    cols = ["s1", "s2"]
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{font}" role="img" aria-label="End-to-end agent results by question set">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="{left}" y="30" font-size="17" font-weight="600" fill="{t["text"]}">'
         'End-to-end agent answers, scored by rules</text>',
         f'<text x="{left}" y="52" font-size="13" fill="{t["muted"]}">'
         f'{runs[0][1]["run"]["model"]} via GitHub Models. Bars: share of questions; whiskers: Wilson 95% intervals.</text>']
    lx = left
    for (name, _), c in zip(runs, cols):
        e.append(f'<rect x="{lx}" y="66" width="12" height="12" rx="3" fill="{t[c]}"/>')
        e.append(f'<text x="{lx + 18}" y="76.5" font-size="13" fill="{t["text"]}">{name}</text>')
        lx += 40 + 7.5 * len(name)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        e.append(f'<line x1="{left}" x2="{W - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{t["grid"]}"/>')
        e.append(f'<text x="{left - 10}" y="{y(v) + 4:.1f}" font-size="12" text-anchor="end" '
                 f'fill="{t["muted"]}">{int(v * 100)}%</text>')
    gw = pw / len(AGENT_METRICS)
    bw = min(56, (gw - 30) / len(runs))
    for gi, (label, get) in enumerate(AGENT_METRICS):
        cx = left + gw * (gi + 0.5)
        for si, ((_, res), c) in enumerate(zip(runs, cols)):
            r = get(res["summary"])
            if not r["n"]:
                continue
            x = cx + (si - len(runs) / 2) * (bw + 2) + 1
            ty = y(r["rate"]); h = top + ph - ty; rr = min(4, h)
            e.append(f'<path d="M{x},{top + ph} V{ty + rr:.1f} Q{x},{ty:.1f} {x + rr},{ty:.1f} H{x + bw - rr} '
                     f'Q{x + bw},{ty:.1f} {x + bw},{ty + rr:.1f} V{top + ph} Z" fill="{t[c]}"/>')
            lo, hi = r["ci95"]; mx = x + bw / 2
            e.append(f'<line x1="{mx}" x2="{mx}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="{t["text"]}" stroke-width="1.5"/>')
            for v in (lo, hi):
                e.append(f'<line x1="{mx - 5}" x2="{mx + 5}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{t["text"]}" stroke-width="1.5"/>')
            e.append(f'<text x="{mx}" y="{min(y(hi), ty) - 7:.1f}" font-size="12" font-weight="600" '
                     f'text-anchor="middle" fill="{t["text"]}">{r["k"]}/{r["n"]}</text>')
        e.append(f'<text x="{cx}" y="{top + ph + 24}" font-size="13" text-anchor="middle" fill="{t["text"]}">{label}</text>')
    e.append(f'<line x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}" stroke="{t["muted"]}"/>')
    e.append("</svg>")
    return "\n".join(e)


def main():
    data = results()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        (out / f"retrieval-{name}.svg").write_text(svg(data, theme))
    runs = []
    for split, label in [("dev", "Development set"), ("holdout", "Held-out set")]:
        f = ROOT / "eval" / "results" / f"agent-{split}.json"
        if f.exists():
            runs.append((f"{label} (n = {json.loads(f.read_text())['summary']['n_questions']})",
                         json.loads(f.read_text())))
    if runs:
        for name, theme in THEMES.items():
            (out / f"agent-{name}.svg").write_text(agent_svg(runs, theme))
    for label, res in data:
        print(label, {k: (v["k"], v["n"], v["ci95"]) for k, v in res.items()})


if __name__ == "__main__":
    main()

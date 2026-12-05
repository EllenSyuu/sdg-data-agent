"""Turn the official UN SDG 4 metadata PDFs into citable sections.

Each metadata file follows the UN harmonized template (format 1.1): numbered
sections such as ``2.a. Definition and concepts (STAT_CONC_DEF)``. We split on
those headings so every passage the agent sees carries an exact citation:
indicator, section number, section title and page.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

INDICATORS = (
    "4.1.1", "4.1.2", "4.2.1", "4.2.2", "4.3.1", "4.4.1",
    "4.5.1", "4.6.1", "4.7.1", "4.a.1", "4.b.1", "4.c.1",
)

SOURCE_URL = "https://unstats.un.org/sdgs/metadata/files/Metadata-{code}.pdf"

# A heading is a section number, a title, and the template code in brackets.
# Titles may wrap onto a second line, hence the lazy multi-line title group.
_TCHAR = r"(?:[^\n(]|\((?![A-Z][A-Z_]{2,}\)))"  # "(s)" or "(i)" may appear inside a title
_HEADING = re.compile(
    rf"(?m)^\s*(?P<num>\d(?:\.[a-z])?)\.?\s+(?P<title>{_TCHAR}{{2,160}}?(?:\n{_TCHAR}{{1,90}}?)?)\s*"
    r"\((?P<code>[A-Z][A-Z_]{2,})\)"
)
_PAGE_MARK = "\f"
_PASSAGE_CHARS = 1400


@dataclass(frozen=True)
class Section:
    indicator: str
    number: str
    title: str
    code: str
    page: int
    text: str

    @property
    def cite(self) -> str:
        return f"SDG metadata {self.indicator}, section {self.number} {self.title}"

    @property
    def url(self) -> str:
        return source_url(self.indicator)


def file_code(indicator: str) -> str:
    """``4.a.1`` -> ``04-0a-01`` as used in the UN Statistics Division file names."""
    goal, target, number = indicator.split(".")
    target = target.zfill(2) if target.isdigit() else f"0{target}"
    return f"{int(goal):02d}-{target}-{int(number):02d}"


def source_url(indicator: str) -> str:
    return SOURCE_URL.format(code=file_code(indicator))


def pdf_text(path: Path) -> str:
    """Plain text of a PDF, pages separated by form feeds."""
    from pypdf import PdfReader

    pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
    return (_PAGE_MARK + "\n").join(_clean(p) for p in pages)


def _clean(page: str) -> str:
    page = re.sub(r"(?m)^\s*Last updated:.*$", "", page)
    page = re.sub(r"[ \t]+", " ", page)
    return page.strip()


def split_sections(indicator: str, text: str) -> list[Section]:
    heads = list(_HEADING.finditer(text))
    out: list[Section] = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end].replace(_PAGE_MARK, "\n").strip()
        if not body:  # parent headings such as "2. Definition, concepts..." with no own text
            continue
        out.append(Section(
            indicator=indicator,
            number=m.group("num"),
            title=" ".join(m.group("title").split()),
            code=m.group("code"),
            page=text.count(_PAGE_MARK, 0, m.start("num")) + 1,
            text=re.sub(r"\n{3,}", "\n\n", body),
        ))
    return out


def passages(sections: list[Section], size: int = _PASSAGE_CHARS) -> list[Section]:
    """Split long sections into overlapping passages that keep the same citation."""
    out: list[Section] = []
    for s in sections:
        if len(s.text) <= size:
            out.append(s)
            continue
        paras = [p for p in re.split(r"\n\s*\n|\n(?=[A-Z(])", s.text) if p.strip()]
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) > size:
                out.append(_with_text(s, buf))
                buf = buf[-200:]  # small overlap so a sentence split across passages is still found
            buf = f"{buf}\n{p}".strip()
        if buf:
            out.append(_with_text(s, buf))
    return out


def _with_text(s: Section, text: str) -> Section:
    return Section(s.indicator, s.number, s.title, s.code, s.page, text)


def build(pdf_dir: Path, out: Path) -> dict:
    """Parse every PDF in ``pdf_dir`` (named ``4.1.1.pdf`` ...) into a JSON corpus."""
    records, files = [], {}
    for indicator in INDICATORS:
        path = pdf_dir / f"{indicator}.pdf"
        if not path.exists():
            continue
        files[indicator] = hashlib.sha256(path.read_bytes()).hexdigest()
        records += [asdict(s) for s in split_sections(indicator, pdf_text(path))]
    corpus = {"files": files, "sections": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    return corpus


def load(path: Path) -> list[Section]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Section(**r) for r in data["sections"]]

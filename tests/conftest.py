import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

from sdg_agent.corpus import load  # noqa: E402
from sdg_agent.search import Index  # noqa: E402

CORPUS = ROOT / "corpus" / "sections.json"


def pytest_collection_modifyitems(config, items):
    if not CORPUS.exists():
        skip = pytest.mark.skip(reason="run `sdg-agent fetch` and `sdg-agent build` first")
        for item in items:
            if "corpus_path" in getattr(item, "fixturenames", ()) or "index" in getattr(item, "fixturenames", ()):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def corpus_path():
    return CORPUS


@pytest.fixture(scope="session")
def sections():
    return load(CORPUS)


@pytest.fixture(scope="session")
def index(sections):
    return Index(sections)

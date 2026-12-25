"""Code never cites a design doc: the docs point at the code, not the other way
round, so a doc can be split, renamed or rewritten without touching the code.
The one source code cites is the rulebook, by page."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_CITATION = re.compile(r"\b[\w-]+\.md\b|\bR\d+(\.\d+)?\b")  # a Markdown file, or a design doc's item ID


def sources() -> list[Path]:
    """Every Python file of every package's code."""
    return sorted((ROOT / "packages").glob("*/src/**/*.py"))


def citations(source: Path) -> list[str]:
    """The lines of a file that cite a doc, with their numbers."""
    lines = source.read_text(encoding="utf-8").splitlines()
    return [f"{number}: {line.strip()}" for number, line in enumerate(lines, 1) if DOC_CITATION.search(line)]


def test_no_source_file_cites_a_doc():
    files = sources()
    assert files, "the packages' sources were not found"
    offenders = {str(source.relative_to(ROOT)): citations(source) for source in files if citations(source)}
    assert offenders == {}

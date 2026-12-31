"""Build the benchmark corpus from the Python PEPs (public domain / CC0).

The cleaned text files are already committed in benchmark/corpus, so you only need
this script to rebuild or extend them:

    git clone https://github.com/python/peps
    git -C peps checkout e003f7d714e00bf9432f4caffe9b7f8e3a69282d
    python benchmark/prepare_corpus.py peps
"""
import re
import sys
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

PEPS = [
    405, 440, 518, 621, 668, 723,   # packaging and environments
    498, 616, 701,                  # strings
    544, 604, 655, 698,             # typing
    492, 654, 684, 703,             # async, exceptions, concurrency
    557, 572, 584, 618,             # language and built-ins
    506, 594, 615,                  # standard library
]


def clean_rst(raw: str) -> str:
    """Turn a PEP's reStructuredText into plain text. First line is the title."""
    header, _, body = raw.partition("\n\n")
    title = re.search(r"^Title:\s*(.+)$", header, re.M).group(1).strip()

    body = re.sub(r"^\.\. (?:\[\d+\]|\[#[^\]]*\]|_[^:]*:).*(?:\n[ \t]+\S.*)*", "", body, flags=re.M)  # link targets
    body = re.sub(r"^[ \t]*\.\. [\w-]+::.*$", "", body, flags=re.M)            # directives
    body = re.sub(r"^[=\-~^'\"*#+`.]{3,}[ \t]*$", "", body, flags=re.M)        # heading underlines
    body = re.sub(r":pep:`(?:[^`<]*<)?(\d+)[^`]*`", r"PEP \1", body)           # :pep:`572`
    body = re.sub(r":[\w:+.]+:`~?([^`<]+?)(?:\s*<[^`]*>)?`", r"\1", body)        # other roles
    body = re.sub(r"`([^`<]+?)\s*<[^`>]*>`__?", r"\1", body)                   # `text <url>`_
    body = body.replace("``", "").replace("`_", "").replace("`", "")
    body = re.sub(r"\s?\[#?[\w-]+\]_", "", body)                               # footnote marks
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return f"{title}\n\n{body}\n"


def main() -> None:
    src = Path(sys.argv[1]) / "peps"
    CORPUS_DIR.mkdir(exist_ok=True)
    for number in PEPS:
        raw = (src / f"pep-{number:04d}.rst").read_text(encoding="utf-8")
        if not re.search(r"public\s+domain|CC0", raw):
            raise SystemExit(f"PEP {number} has no public-domain notice: do not redistribute it")
        (CORPUS_DIR / f"pep-{number:04d}.txt").write_text(clean_rst(raw), encoding="utf-8")
    print(f"Wrote {len(PEPS)} files to {CORPUS_DIR}")


if __name__ == "__main__":
    main()

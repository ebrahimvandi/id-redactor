"""Printed blank-form text ("boilerplate") that must never be redacted.

The vocabulary is learned from blank forms (``idredact learn-blank``).  It ships
with text learned from the current IRS 1040 / W-2 / 1099 / 1098 / W-9 /
schedule PDFs and can be extended with any other blank form the user has.
"""
from __future__ import annotations

import gzip
import re
from functools import lru_cache
from pathlib import Path

from .textutil import norm_text

DATA_DIR = Path(__file__).parent / "data"
BUILTIN = DATA_DIR / "boilerplate.txt.gz"
USER_FILE = Path.home() / ".idredact" / "boilerplate_user.txt.gz"

# Phrases that are never personal even when they look like names / addresses.
ALWAYS_SAFE = [
    "internal revenue service", "department of the treasury", "social security administration",
    "united states", "u s", "irs", "omb no", "privacy act", "paperwork reduction act",
]


def _bigrams(words: list[str]) -> list[str]:
    return [words[i] + " " + words[i + 1] for i in range(len(words) - 1)]


class Boilerplate:
    def __init__(self, lines: set[str]):
        self.lines = lines
        self.bigrams: set[str] = set()
        self.vocab: set[str] = set()
        for ln in lines:
            ws = ln.split()
            self.vocab.update(ws)
            self.bigrams.update(_bigrams(ws))

    def contains(self, text: str) -> bool:
        n = norm_text(text)
        if not n:
            return True
        if not re.search(r"[a-z]", n):
            # numbers are printed form text only as short exact items (box numbers, years)
            return n in self.lines and len(n.replace(" ", "")) <= 4
        if n in self.lines or n in ALWAYS_SAFE:
            return True
        ws = n.split()
        if len(ws) >= 3:
            bg = _bigrams(ws)
            hit = sum(1 for b in bg if b in self.bigrams)
            return hit / len(bg) >= 0.85
        return False

    def is_vocab(self, word: str) -> bool:
        return norm_text(word) in self.vocab


def _read(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


@lru_cache(maxsize=1)
def load() -> Boilerplate:
    return Boilerplate(_read(BUILTIN) | _read(USER_FILE))


def extract_lines_from_pdf(path: str | Path) -> set[str]:
    """Normalised text lines + gap-split segments of a blank PDF form."""
    import pymupdf
    out: set[str] = set()
    doc = pymupdf.open(path)
    for page in doc:
        d = page.get_text("dict")
        for b in d["blocks"]:
            for l in b.get("lines", []):
                txt = " ".join(s["text"] for s in l["spans"])
                for part in re.split(r"\s{3,}", txt):
                    n = norm_text(part)
                    if n:
                        out.add(n)
                n = norm_text(txt)
                if n:
                    out.add(n)
        # word-level segments split by large gaps (mirrors runtime segmentation)
        words = page.get_text("words")
        by_line: dict = {}
        for w in words:
            by_line.setdefault((w[5], w[6]), []).append(w)
        for ws in by_line.values():
            ws.sort(key=lambda w: w[0])
            cur = [ws[0]]
            for w in ws[1:]:
                h = max(1.0, w[3] - w[1])
                if w[0] - cur[-1][2] > 1.6 * h:
                    n = norm_text(" ".join(x[4] for x in cur))
                    if n:
                        out.add(n)
                    cur = [w]
                else:
                    cur.append(w)
            n = norm_text(" ".join(x[4] for x in cur))
            if n:
                out.add(n)
    return out


def learn(pdfs: list[str | Path], builtin: bool = False) -> int:
    target = BUILTIN if builtin else USER_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = _read(target)
    before = len(lines)
    for p in pdfs:
        lines |= extract_lines_from_pdf(p)
    with gzip.open(target, "wt", encoding="utf-8") as f:
        for ln in sorted(lines):
            f.write(ln + "\n")
    load.cache_clear()
    return len(lines) - before

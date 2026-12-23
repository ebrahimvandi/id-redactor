"""Optional spaCy person-name recogniser for prose (letters, statements).

Install with:  uv pip install spacy  &&  uv run python -m spacy download en_core_web_md
If spaCy or the model is missing, the detector is silently skipped.
"""
from __future__ import annotations

import threading
from functools import lru_cache

_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _nlp():
    try:
        import spacy
    except Exception:
        return None
    for model in ("en_core_web_md", "en_core_web_sm", "en_core_web_lg"):
        try:
            return spacy.load(model, disable=["lemmatizer", "textcat"])
        except Exception:
            continue
    return None


def available() -> bool:
    return _nlp() is not None


def persons(text: str) -> list[tuple[int, int]]:
    nlp = _nlp()
    if nlp is None:
        return []
    with _LOCK:
        doc = nlp(text)
    return [(e.start_char, e.end_char) for e in doc.ents if e.label_ == "PERSON"]

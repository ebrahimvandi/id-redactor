"""Text normalisation helpers."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")

# characters OCR commonly confuses with digits, used only inside digit-dominant tokens
_DIGIT_CONFUSABLE = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1",
                                   "i": "1", "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2",
                                   "g": "9", "q": "9", "G": "6", "T": "7"})


def fold(s: str) -> str:
    """Unicode -> ASCII-ish, curly quotes to straight."""
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", "-").replace("\u2013", "-").replace("\u2010", "-").replace("\u2011", "-")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def norm_text(s: str) -> str:
    """Lowercase, fold, strip punctuation, collapse whitespace."""
    s = fold(s).lower()
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def norm_key(s: str) -> str:
    """Uppercase normalised key used for entity identity."""
    return _norm_value(s) if len(s) < 200 else norm_text(s).upper()


@lru_cache(maxsize=100_000)
def _norm_value(s: str) -> str:      # the same names come by thousands of times in a large folder
    return norm_text(s).upper()


def digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def digits_ocr(s: str) -> str:
    """Digits after mapping OCR-confusable letters, only if the token is digit-dominant."""
    core = re.sub(r"[\s\-./()]", "", s)
    if not core:
        return ""
    nd = sum(c.isdigit() for c in core)
    if nd / len(core) >= 0.6:
        return digits(core.translate(_DIGIT_CONFUSABLE))
    return digits(core)


def is_amount(tok: str) -> bool:
    """Looks like a money amount (has decimals or thousands separators)."""
    t = tok.strip("$()").strip()
    return bool(re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d{1,2})?|-?\d+\.\d{2}", t))


def looks_like_name_token(t: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][A-Za-z'\-\.]*|[A-Z]\.?", t))


def levenshtein_le(a: str, b: str, k: int) -> bool:
    if abs(len(a) - len(b)) > k:
        return False
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b, score_cutoff=k) <= k

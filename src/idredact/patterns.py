"""Regular-expression detectors with validation (checksums, number-range rules)."""
from __future__ import annotations

import re

from .config import TOLL_FREE_PREFIXES, ALLOW_EMAIL_DOMAINS
from .textutil import digits, digits_ocr, is_amount

STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC "
          "ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR VI GU AS MP AA AE AP").split()
STATE_NAMES = ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
               "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
               "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
               "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
               "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
               "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
               "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming", "District of Columbia",
               "Puerto Rico"]
_STATE_ALT = "|".join(STATES) + "|" + "|".join(n.replace(" ", r"\s+") for n in STATE_NAMES)

STREET_SUFFIX = (r"street|st|avenue|ave|av|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|circle|cir|way|place|pl|"
                 r"terrace|ter|parkway|pkwy|highway|hwy|trail|trl|square|sq|loop|run|pike|alley|aly|row|crossing|xing|"
                 r"path|point|pt|plaza|plz|ridge|rdg|cove|cv|bend|creek|crk|hollow|holw|glen|grove|grv|heights|hts|"
                 r"hill|hl|hills|meadow|meadows|park|pass|walk|landing|lndg|commons|green|manor|mews|oval|estates|"
                 r"expressway|expy|freeway|fwy|route|rte|turnpike|tpke|center|ctr|station|sta|harbor|hbr|isle|"
                 r"junction|jct|knoll|knl|mount|mt|mountain|orchard|valley|vly|view|vw|villa|village|vlg|ville|"
                 r"broadway|esplanade|close|gardens|gdns")
UNIT = r"(?:apt|apartment|unit|suite|ste|#|bldg|building|fl|floor|rm|room|lot|spc|space|dept)\.?\s*#?\s*[A-Za-z0-9\-]{1,6}"

# OCR reads comb-box dividers as '|' (or brackets); between digits they are separators, not ones.
COMB_PIPE = re.compile(r"(?<=[\dOoIlSB])[|\[\]](?=\s?[\dOoIlSB])|(?<=[\dOoIlSB]\s)[|\[\]](?=[\dOoIlSB])")

RX = {
    "ssn": re.compile(r"(?<![\w\-/.])(?!000|666|9\d\d)(\d{3})([- ]?)(?!00)(\d{2})\2(?!0000)(\d{4})(?![\w\-/])"),
    "itin": re.compile(r"(?<![\w\-/.])(9\d{2})([- ]?)(5\d|6[0-5]|7\d|8[0-8]|9[0-24-9])\2(\d{4})(?![\w\-/])"),
    "ssn_masked": re.compile(r"(?<![\w])(?:[Xx*\u2022#]{3}[- ]?[Xx*\u2022#]{2}[- ]?\d{4}|[Xx*\u2022#]{5}\d{4})(?![\w])"),
    "ein": re.compile(r"(?<![\w\-/.])(\d{2})-(\d{7})(?![\w\-/])"),
    "ein_masked": re.compile(r"(?<![\w])[Xx*]{2}-[Xx*]{3}\d{4}(?![\w])"),
    "phone": re.compile(r"(?<![\w\-])(?:\+?1[\s.\-]?)?(?:\(\s?([2-9]\d{2})\s?\)\s?|([2-9]\d{2})[\s.\-])([2-9]\d{2})[\s.\-](\d{4})"
                        r"(?:\s?(?:x|ext\.?)\s?\d{1,5})?(?![\w\-])", re.I),
    "email": re.compile(r"[A-Za-z0-9._%+\-]+\s?@\s?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "card": re.compile(r"(?<![\d\-])(?:\d[ \-]?){12,18}\d(?![\d\-])"),
    "nine": re.compile(r"(?<![\w\-/.,$])(\d{9})(?![\w\-/.,])"),
    "acct_masked": re.compile(r"(?<![\w*\u2022])[*Xx\u2022]{2,}[- ]?\d{3,6}(?![\w])"),
    "ptin": re.compile(r"(?<![\w])P\d{8}(?![\w])"),
    "street": re.compile(
        r"(?<![\w])(?:\d{1,6}[A-Za-z]?(?:-\d{1,4})?\s*(?:[NSEW]\.?\s+|North\s+|South\s+|East\s+|West\s+|[NS][EW]\s+)?"
        r"(?:[A-Za-z0-9.'\-]+\s+){0,4}(?:" + STREET_SUFFIX + r")\.?(?:\s+[NSEW]{1,2}\.?)?"
        r"(?:\s*,?\s*" + UNIT + r")?)(?![\w])", re.I),
    "pobox": re.compile(r"(?<![\w])(?:P\.?\s?O\.?\s*Box|Post\s+Office\s+Box|PMB|Rural\s+Route|RR)\s*#?\s*\d+[A-Za-z]?(?![\w])", re.I),
    "unit": re.compile(r"(?<![\w])" + UNIT + r"(?![\w])", re.I),
    "cityline": re.compile(
        r"(?P<city>[A-Za-z][A-Za-z.'\-]*(?:\s+[A-Za-z][A-Za-z.'\-]*){0,3})\s*,?\s+(?P<state>" + _STATE_ALT +
        r")\.?\s*,?\s*(?P<zip>\d{5}(?:[\- ]\d{4})?)(?![\w\-])"),   # OCR may glue state and ZIP
    "zip": re.compile(r"(?<![\w\-.,$])\d{5}(?:-\d{4})?(?![\w\-.,])"),
    "date": re.compile(r"(?:\d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})|\d{4}-\d{2}-\d{2}|"
                       r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})", re.I),
}

CTX = {
    "ssn": re.compile(r"\b(ssn|social security|soc\.? sec|tin|taxpayer id|itin|identifying number)\b", re.I),
    "ein": re.compile(r"\b(ein|fein|employer id|employer identification|federal id|payer'?s tin|tax id)\b", re.I),
    "routing": re.compile(r"\b(routing|rtn|aba|r/t|transit)\b", re.I),
    "phone": re.compile(r"\b(phone|tel|telephone|fax|cell|mobile|call)\b", re.I),
}

CONTEXT_VALUE = [
    # (field, regex capturing the value in group "v")
    ("account", re.compile(r"\b(?:account|acct|a/c)\.?\s*(?:number|nurnber|no\.?|#|num(?:ber)?)?\s*[:#]?\s*(?:ending\s+in\s*)?"
                           r"(?P<v>[A-Za-z0-9*Xx\u2022][A-Za-z0-9*\u2022\-]{2,24})", re.I)),
    ("account", re.compile(r"\bending\s+in\s*[:#]?\s*(?P<v>[*Xx\u2022]*\d{3,6})\b", re.I)),
    ("dob", re.compile(r"\b(?:date\s+of\s+birth|birth\s*date|d\.?o\.?b\.?|born(?:\s+on)?)\s*[:#]?\s*(?P<v>" +
                       RX["date"].pattern + ")", re.I)),
    ("id", re.compile(r"\b(?:ptin|ip\s*pin|identity\s+protection\s+pin|driver'?s?\s+licen[cs]e(?:\s+(?:no\.?|number|#))?|"
                      r"licen[cs]e\s+(?:no\.?|number|#)|member\s+(?:id|no\.?|number)|policy\s+(?:no\.?|number|#)|"
                      r"employee\s+(?:id|no\.?|number|#)|emp\.?\s*(?:id|#)|customer\s+(?:id|no\.?|number|#)|"
                      r"control\s+(?:no\.?|number)|loan\s+(?:no\.?|number|#)|claim\s+(?:no\.?|number|#)|"
                      r"passport\s+(?:no\.?|number|#)|patient\s+(?:id|no\.?|number))\s*[:#]?\s*(?P<v>[A-Za-z0-9][A-Za-z0-9\-]{2,24})", re.I)),
    ("routing", re.compile(r"\b(?:routing|rtn|aba)\s*(?:number|no\.?|#)?\s*[:#]?\s*(?P<v>\d{9})\b", re.I)),
    ("ssn", re.compile(r"\b(?:ssn|social\s+security\s+(?:number|no\.?)|soc\.?\s*sec\.?\s*(?:no\.?|#)?|itin|tin)\s*[:#]?\s*(?P<v>\d{9})\b", re.I)),
    ("ein", re.compile(r"\b(?:ein|fein|employer\s+id(?:entification)?\s+(?:number|no\.?))\s*[:#]?\s*(?P<v>\d{9})\b", re.I)),
    ("phone", re.compile(r"\b(?:phone|tel|telephone|cell|mobile|fax)\.?\s*(?:no\.?|number|#)?\s*[:#]?\s*(?P<v>\d{10})\b", re.I)),
]


def aba_ok(d: str) -> bool:
    if len(d) != 9 or not d.isdigit():
        return False
    w = [3, 7, 1] * 3
    return sum(int(c) * k for c, k in zip(d, w)) % 10 == 0


def luhn_ok(d: str) -> bool:
    if not d.isdigit() or len(d) < 13:
        return False
    tot, alt = 0, False
    for c in reversed(d):
        n = int(c)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        tot += n
        alt = not alt
    return tot % 10 == 0


EIN_PREFIXES = {f"{i:02d}" for i in list(range(1, 7)) + list(range(10, 17)) + list(range(20, 28)) +
                list(range(30, 49)) + list(range(50, 69)) + list(range(71, 78)) + list(range(80, 89)) +
                list(range(90, 96)) + [98, 99]}


def digitfix(text: str) -> str:
    """Map OCR-confusable letters to digits inside digit-dominant words (1:1, offsets preserved)."""
    out = []
    for m in re.finditer(r"\S+|\s+", text):
        tok = m.group()
        if tok.isspace():
            out.append(tok)
            continue
        core = re.sub(r"[\-./()]", "", tok)
        nd = sum(c.isdigit() for c in core)
        if core and nd >= 4 and nd / len(core) >= 0.7:
            from .textutil import _DIGIT_CONFUSABLE
            out.append(tok.translate(_DIGIT_CONFUSABLE))
        else:
            out.append(tok)
    return "".join(out)


def scan(text: str) -> list[tuple[str, int, int, float]]:
    """Return (field, start, end, confidence) matches in a line of text."""
    res: list[tuple[str, int, int, float]] = []
    text = COMB_PIPE.sub(" ", text)       # '527|87|9174' -> '527 87 9174' (same length, offsets kept)
    t = digitfix(text)

    for m in RX["ssn"].finditer(t):
        if m.group(2) == "":
            if not CTX["ssn"].search(text[:m.start()]):
                continue
        res.append(("ssn", m.start(), m.end(), 0.97 if m.group(2) else 0.85))
    for m in RX["itin"].finditer(t):
        if m.group(2) == "" and not CTX["ssn"].search(text[:m.start()]):
            continue
        res.append(("ssn", m.start(), m.end(), 0.95))
    for m in RX["ssn_masked"].finditer(t):
        res.append(("ssn", m.start(), m.end(), 0.9))
    for m in RX["ein"].finditer(t):
        if m.group(1) in EIN_PREFIXES:
            res.append(("ein", m.start(), m.end(), 0.93))
    for m in RX["ein_masked"].finditer(t):
        res.append(("ein", m.start(), m.end(), 0.85))
    for m in RX["phone"].finditer(t):
        area = m.group(1) or m.group(2)
        if area in TOLL_FREE_PREFIXES:
            continue
        res.append(("phone", m.start(), m.end(), 0.9))
    for m in RX["email"].finditer(text):
        dom = m.group().split("@")[-1].strip().lower()
        if any(dom.endswith(a.lstrip(".")) for a in ALLOW_EMAIL_DOMAINS):
            continue
        res.append(("email", m.start(), m.end(), 0.97))
    for m in RX["card"].finditer(t):
        d = digits(m.group())
        if 13 <= len(d) <= 19 and d[0] in "3456" and luhn_ok(d) and len(set(d)) > 1:
            res.append(("card", m.start(), m.end(), 0.9))
    for m in RX["acct_masked"].finditer(t):
        if not any(r[1] <= m.start() < r[2] for r in res if r[0] == "ssn"):
            res.append(("account", m.start(), m.end(), 0.8))
    for m in RX["ptin"].finditer(text):
        res.append(("id", m.start(), m.end(), 0.85))
    for m in RX["nine"].finditer(t):
        d = m.group(1)
        before = text[:m.start()]
        if CTX["routing"].search(before) and aba_ok(d):
            res.append(("routing", m.start(), m.end(), 0.92))
        elif CTX["ein"].search(before):
            res.append(("ein", m.start(), m.end(), 0.85))
    for fld, rx in CONTEXT_VALUE:
        for m in rx.finditer(t):
            v = m.group("v")
            s, e = m.start("v"), m.end("v")
            if is_amount(v):
                continue
            if fld in ("account", "id"):
                nd = sum(c.isdigit() for c in v)
                masked = sum(c in "*Xx\u2022" for c in v)
                if nd < 2 or (nd < 4 and masked == 0 and fld == "account"):
                    continue
                if re.fullmatch(r"(19|20)\d\d", v):  # a year, not an account
                    continue
            res.append((fld, s, e, 0.85))
    return res


def scan_address(text: str) -> list[tuple[str, int, int, float]]:
    out = []
    for m in RX["pobox"].finditer(text):
        out.append(("street", m.start(), m.end(), 0.9))
    for m in RX["street"].finditer(text):
        s = m.group()
        # require the token before the suffix to be a word (avoid "12 Total st...")
        if re.match(r"^\d+\s+(?:of|and|to|the|from|for|in|on)\b", s, re.I):
            continue
        out.append(("street", m.start(), m.end(), 0.85))
    for m in RX["cityline"].finditer(text):
        out.append(("city", m.start("city"), m.end("city"), 0.85))
        out.append(("state", m.start("state"), m.end("state"), 0.85))
        out.append(("zip", m.start("zip"), m.end("zip"), 0.85))
    return out


# ------------------------------------------------------------------ value validators for labelled regions
NAME_TOKEN = re.compile(r"^[A-Za-z][A-Za-z'\-\.]*,?$|^[A-Za-z]\.?$|^&$|^and$", re.I)


def collapse_comb(v: str) -> str:
    """'1 2 3 4 5' (comb boxes / letter-spaced text) -> '12345'.  OCR often reads the comb dividers
    as '|' - between digits those are separators, not ones."""
    v = COMB_PIPE.sub(" ", v)
    toks = v.split()
    if len(toks) >= 3 and all(len(t) == 1 for t in toks):
        return "".join(toks)
    # comb runs separated by printed dashes: '1 2 3 - 4 5 - 6 7 8 9'
    if len(toks) >= 5 and all(len(t) == 1 for t in toks) is False and all(len(t) == 1 or t in "-\u2013" for t in toks):
        return "".join(t for t in toks if t not in "-\u2013")
    return v


def validate(field: str, v: str) -> bool:
    v = v.strip()
    if not v:
        return False
    if field not in ("first_name", "last_name", "name", "org_name", "street", "address", "city", "cityline",
                     "state", "country", "occupation"):
        v = collapse_comb(v)
    toks = v.split()
    letters = sum(c.isalpha() for c in v)
    ndig = sum(c.isdigit() for c in v)
    if field in ("first_name", "last_name", "name"):
        maxt = 4 if field != "name" else 8
        if len(toks) > maxt or len(v) > 70 or ndig > 0 or "$" in v:
            return False
        good = sum(1 for t in toks if NAME_TOKEN.match(t))
        return good >= max(1, len(toks) - 1) and letters >= 2
    if field == "org_name":
        return len(toks) <= 12 and letters >= max(2, 0.4 * len(v.replace(" ", ""))) and not is_amount(v)
    if field == "ssn":
        return len(digits_ocr(v)) == 9 or bool(RX["ssn_masked"].search(v)) or bool(re.fullmatch(r"[Xx*\u2022#\- ]{4,}\d{4}", v))
    if field == "ein":
        return len(digits_ocr(v)) == 9 or bool(RX["ein_masked"].search(v)) or bool(re.fullmatch(r"[Xx*\u2022#\- ]{3,}\d{4}", v))
    if field == "street":
        return letters >= 2 and len(v) <= 90 and (ndig > 0 or bool(RX["pobox"].search(v)) or
                                                    bool(re.search(r"\b(" + STREET_SUFFIX + r")\b", v, re.I)))
    if field == "address":
        return letters >= 2 and (letters + ndig) >= 3 and len(v) <= 120 and not is_amount(v)
    if field == "apt":
        return len(v) <= 12 and len(toks) <= 3 and (ndig > 0 or len(v) <= 4)
    if field == "city":
        return letters >= 2 and ndig == 0 and len(toks) <= 5
    if field == "cityline":
        return letters >= 2 and len(v) <= 90
    if field == "zip":
        if re.fullmatch(r"\d{5}(-\d{4})?", v):
            return True
        # foreign postal codes (K1A 0B1, SW1A 1AA, 10115-...) - never amounts
        return (len(v) <= 10 and ndig >= 2 and not re.search(r"[,.$]", v) and len(toks) <= 2
                and bool(re.fullmatch(r"[A-Za-z0-9\- ]+", v)))
    if field in ("state", "country", "occupation"):
        return letters >= 2 and ndig == 0
    if field == "phone":
        d = digits_ocr(v)
        return 7 <= len(d) <= 15 and letters <= 4
    if field == "email":
        return "@" in v and "." in v.split("@")[-1]
    if field == "routing":
        return len(digits_ocr(v)) == 9
    if field == "account":
        masked = sum(c in "*Xx\u2022#" for c in v)
        return (4 <= len(v) <= 34 and len(toks) <= 3 and not is_amount(v) and
                (ndig >= 3 or (masked >= 2 and ndig >= 2)))
    if field == "id":
        return 2 <= len(v) <= 30 and len(toks) <= 3 and not is_amount(v) and (ndig >= 2 or (letters >= 4 and len(toks) == 1))
    if field == "dob":
        return bool(RX["date"].search(v))
    if field == "signature":
        return True
    return False

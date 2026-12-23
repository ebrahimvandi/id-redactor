"""Form knowledge: printed labels that announce where identifiers live.

Each rule maps a printed label (as found on IRS / bank / payroll forms) to the
semantic field type of the value that sits next to it, the *party* the value
belongs to, and how the value is laid out relative to the label.

Labels are matched against ``label_norm(text)``: lowercase, ASCII folded,
apostrophes removed (``Employee's`` -> ``employees``), other punctuation -> space.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .textutil import fold


def label_norm(s: str) -> str:
    s = fold(s).lower()
    s = re.sub(r"['`]", "", s)
    s = re.sub(r"[^a-z0-9#@]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# layouts
SINGLE = "single"      # one value (first line next to / under the label)
BLOCK = "block"        # name line + address lines (+ phone)
ADDR = "addr"          # address lines only
CITYLINE = "cityline"  # "city, ST 12345"
ROWVAL = "rowval"      # label on the left, one value per column to the right (dependents grid)
SIG = "sig"            # signature area
NONE = "none"          # label only (bounds other regions, never redacted itself)

ORG_PARTIES = {"employer", "payer", "lender", "firm", "requester", "business", "filer", "trustee", "issuer", "bank"}


@dataclass(frozen=True)
class LabelRule:
    pattern: str
    field: Optional[str]          # value field type (None for NONE layout)
    party: Optional[str] = None   # None -> inherit from row / column context
    layout: str = SINGLE
    max_lines: int = 2
    expect: Optional[str] = None  # validator key; defaults to field
    conf: float = 0.95

    def compiled(self):
        return re.compile(self.pattern)


R = LabelRule
RULES: list[LabelRule] = [
    # ---------------------------------------------------------------- multi-line name/address blocks
    R(r"(recipients )?lenders name street address", "block", "lender", BLOCK, 6),
    R(r"filers name street address", "block", "filer", BLOCK, 6),
    R(r"payers name street address", "block", "payer", BLOCK, 6),
    R(r"trustees? (or issuers )?name street address", "block", "trustee", BLOCK, 6),
    R(r"employers name address (and )?zip( code)?", "block", "employer", BLOCK, 6),
    R(r"employees name address (and )?zip( code)?", "block", "employee", BLOCK, 6),
    R(r"employees address (and )?zip( code)?", "address", "employee", ADDR, 5),
    R(r"requesters name and address", "block", "requester", BLOCK, 5),
    R(r"recipients name (street )?address", "block", "recipient", BLOCK, 6),
    R(r"address or description of property securing mortgage", "address", "borrower", ADDR, 3, conf=0.85),
    # ---------------------------------------------------------------- personal names
    R(r"if (a )?joint return spouses first name( and (middle )?initial)?", "first_name", "spouse"),
    R(r"spouses first name( and (middle )?initial)?", "first_name", "spouse"),
    R(r"your first name( and (middle )?initial)?", "first_name", "taxpayer"),
    R(r"employees first name( and (middle )?initial)?", "first_name", "employee"),
    R(r"(\d )?first name( and (middle )?initial)?", "first_name", None, ROWVAL),
    R(r"(\d )?last name", "last_name", None, ROWVAL),
    R(r"names?( s)? shown on (your )?(tax )?return", "name", "taxpayer"),
    R(r"names?( s)? shown on form( \d+\w*)?", "name", "taxpayer"),
    R(r"name of proprietor", "name", "taxpayer"),
    R(r"name of entity individual", "name", "taxpayer"),
    R(r"payers borrowers name", "name", "borrower"),
    R(r"borrowers name", "name", "borrower"),
    R(r"students name", "name", "student"),
    R(r"recipients name", "name", "recipient"),
    R(r"employees name", "name", "employee"),
    R(r"preparers name", "name", "preparer"),
    R(r"designees name", "name", "designee"),
    R(r"(customer|account holder|member|client|participant|insured|patient|tenant|owner|beneficiary|shareholder|policyholder|cardholder|subscriber)s? name", "name", None),
    R(r"employee name", "name", "employee"),
    R(r"business name( disregarded entity name)?", "org_name", "business"),
    R(r"firms name", "org_name", "firm"),
    R(r"payers name", "org_name", "payer"),
    R(r"employers name", "org_name", "employer"),
    R(r"name", "name", None, SINGLE, 1, conf=0.8),           # bare "Name" / "Name:" (only matched as whole label)
    # ---------------------------------------------------------------- TINs
    R(r"spouses social security number", "ssn", "spouse"),
    R(r"your social security number", "ssn", "taxpayer"),
    R(r"employees social security number", "ssn", "employee"),
    R(r"employees ssn", "ssn", "employee"),
    R(r"payers borrowers tin", "ssn", "borrower"),
    R(r"borrowers (tin|ssn)", "ssn", "borrower"),
    R(r"students tin", "ssn", "student"),
    R(r"recipients (tin|identification number|social security number)", "ssn", "recipient"),
    R(r"(recipients )?lenders tin", "ein", "lender"),
    R(r"payers (tin|federal identification number)", "ein", "payer"),
    R(r"filers (tin|federal identification number)", "ein", "filer"),
    R(r"firms ein", "ein", "firm"),
    R(r"employer identification number( ein)?", "ein", None),
    R(r"employer id number( ein)?", "ein", None),
    R(r"(federal )?(employer )?id(entification)? (number|no)( ein)?", "ein", None, conf=0.8),
    R(r"fein|ein", "ein", None),
    R(r"social security number( ssn)?", "ssn", None),
    R(r"(\d )?ssn", "ssn", None, ROWVAL),
    R(r"taxpayer identification number( tin)?|identifying number|tin", "ssn", None, conf=0.85),
    R(r"ptin", "id", "preparer"),
    # ---------------------------------------------------------------- addresses
    R(r"home address( number and street)?", "street", "taxpayer"),
    R(r"business address", "street", "business"),
    R(r"address number street and apt or suite no", "street", "taxpayer"),
    R(r"firms address", "address", "firm", ADDR, 2),
    R(r"street address( including apt no)?", "street", None),
    R(r"mailing address|address", "address", None, ADDR, 3, conf=0.8),
    R(r"apt no|apartment( no)?|unit no|room or suite no|suite no", "apt", None, expect="apt"),
    R(r"country", "country", None),
    R(r"city town or post office state and zip code", "cityline", None, CITYLINE),
    R(r"city or town state or province country and zip( or foreign postal code)?", "cityline", None, CITYLINE),
    R(r"city state and zip( code)?", "cityline", None, CITYLINE),
    R(r"city town or post office", "city", None),
    R(r"city or town", "city", None),
    R(r"city", "city", None, conf=0.8),
    R(r"foreign country name", "country", None),
    R(r"foreign province state county", "state", None),
    R(r"foreign postal code", "zip", None),
    R(r"state or province", "state", None),
    R(r"zip or foreign postal code|zip code|postal code|zip", "zip", None),
    R(r"state", "state", None, conf=0.7),
    # ---------------------------------------------------------------- contact
    R(r"telephone number|telephone no|phone number|phone no|phone|tel", "phone", None),
    R(r"e ?mail address|e ?mail", "email", None),
    # ---------------------------------------------------------------- banking & ids
    R(r"payers rtn( optional)?", "routing", "payer"),
    R(r"routing (transit )?number|routing no|rtn|aba (number|no)", "routing", "bank"),
    R(r"list account numbers?( s)? here( optional)?", "account", None),
    R(r"account (number|no) see instructions", "account", None),
    R(r"if the irs sent (you|your spouse) an identity( protection( pin)?)?( enter it here)?", "id", None),
    R(r"account (number|nurnber|no|#)|acct (number|no|#)|account", "account", None, conf=0.85),
    R(r"control number", "id", "employer"),
    R(r"employers state id number|state identification no|payers state no|state id number", "id", None),
    R(r"identity protection pin|ip pin|personal identification number pin", "id", None),
    R(r"date of birth|birth date|dob", "dob", None),
    R(r"drivers licen[cs]e( number| no)?|license number|state issued id", "id", None),
    R(r"employee (id|number|no|#)|emp (id|no|#)", "id", "employee"),
    R(r"(member|policy|claim|patient|customer|client|loan|contract|certificate) (id|number|no|#)", "id", None),
    # ---------------------------------------------------------------- signatures / occupation
    R(r"(your|spouses|preparers|employees|taxpayers) signature|signature of|signature", "signature", None, SIG),
    R(r"(your |spouses )?occupation", "occupation", None),
    # ---------------------------------------------------------------- label-only (structure)
    R(r"suff|relationship|date|type", None, None, NONE),
]

_COMPILED = [(r, re.compile(r"(?:^|\s)(?:" + r.pattern + r")(?=\s|$)")) for r in RULES]

# Rules that should match only when they are (almost) the entire segment
WHOLE_ONLY = {r"name", r"state", r"city", r"zip or foreign postal code|zip code|postal code|zip",
              r"account (number|nurnber|no|#)|acct (number|no|#)|account", r"phone", r"mailing address|address",
              r"fein|ein", r"(your |spouses )?occupation",
              r"telephone number|telephone no|phone number|phone no|phone|tel",
              r"taxpayer identification number( tin)?|identifying number|tin",
              r"(federal )?(employer )?id(entification)? (number|no)( ein)?",
              r"suff|relationship|date|type", r"(\d )?ssn", r"e ?mail address|e ?mail",
              r"routing (transit )?number|routing no|rtn|aba (number|no)",
              r"(your|spouses|preparers|employees|taxpayers) signature|signature of|signature", r"country",
              r"city", r"(member|policy|claim|patient|customer|client|loan|contract|certificate) (id|number|no|#)"}

_BOX_PREFIX = re.compile(r"^(?:[a-z]|\d{1,2}[a-z]?|\(\d\)|\d)\s+")


@dataclass
class LabelHit:
    rule: LabelRule
    start: int      # char offsets in the *original* segment text
    end: int
    norm: str       # normalised label text


def _map_offsets(text: str):
    """Return (normalised text, list mapping normalised index -> original index)."""
    out, idx = [], []
    prev_space = True
    for i, ch in enumerate(text):
        c = fold(ch).lower()
        if not c:
            continue
        c = c[0]
        if c in "'`":
            continue
        if re.match(r"[a-z0-9#@]", c):
            out.append(c)
            idx.append(i)
            prev_space = False
        elif not prev_space:
            out.append(" ")
            idx.append(i)
            prev_space = True
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def find_labels(text: str) -> list[LabelHit]:
    """Find label phrases in a segment's text.

    A label must start at the beginning of the segment (after an optional box
    marker like ``a``, ``12b``, ``(3)``) or right after another label hit, so
    that prose that merely mentions a label ("enter your social security
    number") is not treated as one.
    """
    norm, idx = _map_offsets(text)
    if not norm:
        return []
    hits: list[LabelHit] = []
    pos = 0
    while pos < len(norm):
        m0 = _BOX_PREFIX.match(norm[pos:])
        start_at = pos + (m0.end() if m0 else 0)
        best = None
        for rule, rx in _COMPILED:
            m = rx.match(norm, start_at - 1 if start_at > 0 and norm[start_at - 1] == " " else start_at)
            if not m:
                continue
            s = m.start() + (1 if norm[m.start()] == " " else 0)
            if s != start_at:
                continue
            e = m.end()
            if rule.pattern in WHOLE_ONLY:
                rest = norm[e:].strip()
                # allow "Name:" / "SSN: 123-45-6789" (a value after it) but not "Name of payer";
                # harmless structural labels ("15 State  Employer's state ID number") may be followed by more labels
                if rest and not re.match(r"^[0-9x*#@]", rest) and not _value_like_rest(text, idx, e):
                    if rule.field not in (None, "state", "country", "occupation") or not _starts_label(norm[e:].strip()):
                        continue
            if best is None or (e - s) > (best[2] - best[1]):
                best = (rule, s, e)
        if best is None:
            break
        rule, s, e = best
        o_start = idx[s]
        o_end = idx[e - 1] + 1 if e - 1 < len(idx) else len(text)
        hits.append(LabelHit(rule=rule, start=o_start, end=o_end, norm=norm[s:e]))
        pos = e + 1
    return hits


def _starts_label(rest: str) -> bool:
    for rule, rx in _COMPILED:
        if rule.pattern in WHOLE_ONLY:
            continue
        m = rx.match(" " + rest)
        if m:
            return True
    return False


def _value_like_rest(text: str, idx, e: int) -> bool:
    """True if the original text right after the label begins with ':' (a value follows)."""
    o = idx[e - 1] + 1 if e - 1 < len(idx) else len(text)
    return text[o:o + 2].lstrip().startswith(":")


PARTY_WORDS = [
    (re.compile(r"\bspouses?\b"), "spouse"),
    (re.compile(r"\byour\b"), "taxpayer"),
    (re.compile(r"\bemployees?\b"), "employee"),
    (re.compile(r"\bemployers?\b"), "employer"),
    (re.compile(r"\brecipients?\b"), "recipient"),
    (re.compile(r"\bborrowers?\b"), "borrower"),
    (re.compile(r"\blenders?\b"), "lender"),
    (re.compile(r"\bpayers?\b"), "payer"),
    (re.compile(r"\bpreparers?\b"), "preparer"),
    (re.compile(r"\bfirms?\b"), "firm"),
    (re.compile(r"\bdesignees?\b"), "designee"),
]

DEPENDENT_HDR = re.compile(r"\bdependent\s*(\d)\b")


def party_from_label(norm_label: str) -> Optional[str]:
    for rx, p in PARTY_WORDS:
        if rx.search(norm_label):
            return p
    return None

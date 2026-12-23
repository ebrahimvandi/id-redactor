"""Cross-document resolution: de-duplicate findings, cluster parties, assign tokens."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Optional

from .config import FIELD_GROUP, TOKEN_SUFFIX, Settings
from .forms import ORG_PARTIES
from .models import Document, Finding, bbox_intersection, bbox_area
from .textutil import digits, norm_key

DETECTOR_PRIORITY = {"field": 6, "label": 5, "profile": 5, "pattern": 4, "address": 3, "known": 2, "ner": 1}
FIELD_SPECIFICITY = {"ssn": 9, "ein": 9, "routing": 8, "card": 8, "email": 8, "phone": 7, "account": 7, "dob": 7,
                     "id": 6, "first_name": 6, "last_name": 6, "street": 6, "city": 5, "zip": 5, "state": 5,
                     "apt": 5, "name": 5, "org_name": 5, "country": 4, "address": 3, "signature": 2, "occupation": 2}


# --------------------------------------------------------------------------- normalisation
def norm_value(field: str, value: str) -> str:
    grp = FIELD_GROUP.get(field, field)
    v = value.strip()
    if grp in ("num", "zip"):
        u = re.sub(r"[\s\-.()/]", "", v.upper()).replace("*", "X").replace("\u2022", "X").replace("#", "X")
        if field == "phone":
            d = digits(u)
            if len(d) == 11 and d.startswith("1"):
                d = d[1:]
            return d
        if re.fullmatch(r"[0-9OIlSB]+", u) and sum(c.isdigit() for c in u) >= len(u) - 1:
            from .textutil import digits_ocr
            return digits_ocr(u)
        return u
    if grp == "id":
        return re.sub(r"[\s\-.]", "", v.upper())
    if grp == "email":
        return re.sub(r"\s", "", v.lower())
    if grp == "dob":
        return digits(v)
    return norm_key(v)


def entity_key(f: Finding) -> tuple:
    return (FIELD_GROUP.get(f.field, f.field), norm_value(f.field, f.value))


# --------------------------------------------------------------------------- dedupe
def _spans(f: Finding):
    return [(s[0], s[1], s[2]) for s in f.segs]


def _overlap(a: Finding, b: Finding) -> bool:
    if a.page != b.page:
        return False
    if a.segs and b.segs:
        for (c1, s1, e1) in _spans(a):
            for (c2, s2, e2) in _spans(b):
                same = (c1 == c2) if c1 != "w" else (c2 == "w" and a.widget == b.widget)
                if same and max(s1, s2) < min(e1, e2):
                    return True
        return False
    for x in a.boxes:
        for y in b.boxes:
            inter = bbox_intersection(x, y)
            if inter > 0.5 * min(bbox_area(x), bbox_area(y)):
                return True
    return False


def dedupe(findings: list[Finding], settings: Settings) -> list[Finding]:
    """Remove overlapping findings, keeping the most trustworthy one."""
    never = {norm_key(t) for t in settings.never_redact}
    fs = [f for f in findings if norm_key(f.value) not in never or not f.value.strip()]

    def score(f: Finding):
        length = sum(e - s for _, s, e in _spans(f)) if f.segs else 0
        return (DETECTOR_PRIORITY.get(f.detector, 0), length, FIELD_SPECIFICITY.get(f.field, 0), f.confidence)

    fs.sort(key=score, reverse=True)
    kept: list[Finding] = []
    by_page: dict[int, list[Finding]] = defaultdict(list)
    for f in fs:
        clash = [k for k in by_page[f.page] if _overlap(f, k)]
        if not clash:
            kept.append(f)
            by_page[f.page].append(f)
            continue
        # keep the uncovered remainder of a partially overlapping lower-priority span
        if f.segs and len(f.segs) == 1 and f.segs[0][0] != "w":
            c, s, e = f.segs[0]
            covered = sorted((ks, ke) for k in clash for (kc, ks, ke) in _spans(k) if kc == c)
            pieces, pos = [], s
            for ks, ke in covered:
                if ks > pos:
                    pieces.append((pos, min(ks, e)))
                pos = max(pos, ke)
            if pos < e:
                pieces.append((pos, e))
            for ps, pe in pieces:  # value/boxes filled later by fix_remainders()
                kept.append(Finding(field=f.field, value="", page=f.page, boxes=[], detector=f.detector,
                                    confidence=f.confidence * 0.9, party=f.party, segs=((c, ps, pe),)))
                by_page[f.page].append(kept[-1])
    return kept


def fix_remainders(doc: Document) -> None:
    """Fill value/boxes for remainder findings created by dedupe (needs segment text)."""
    out = []
    for f in doc.findings:
        if f.value:
            out.append(f)
            continue
        c, s, e = f.segs[0]
        seg = doc.pages[f.page].segments[c]
        txt = seg.text
        while s < e and not txt[s].isalnum():
            s += 1
        while e > s and not txt[e - 1].isalnum():
            e -= 1
        if e - s < 2 or not any(ch.isalnum() for ch in txt[s:e]):
            continue
        f.value = txt[s:e]
        f.segs = ((c, s, e),)
        f.boxes = seg.span_boxes(s, e)
        out.append(f)
    doc.findings = out


# --------------------------------------------------------------------------- parties
PERSON_LABEL = {"taxpayer": "TAXPAYER", "spouse": "SPOUSE", "preparer": "PREPARER", "designee": "DESIGNEE"}
ORG_LABEL = {"employer": "EMPLOYER", "payer": "PAYER", "filer": "PAYER", "trustee": "PAYER", "issuer": "PAYER",
             "lender": "LENDER", "business": "BUSINESS", "firm": "PREPARER_FIRM", "requester": "REQUESTER",
             "bank": "BANK"}
LABEL_RANK = {"TAXPAYER": 0, "SPOUSE": 1, "DEPENDENT": 2, "BUSINESS": 3, "EMPLOYER": 4, "PAYER": 5, "LENDER": 6,
              "BANK": 7, "PERSON": 8, "ORG": 9, "PREPARER": 10, "PREPARER_FIRM": 11, "DESIGNEE": 12, "REQUESTER": 13}


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def assign_party_labels(docs: list[Document]) -> dict[tuple, str]:
    """Map (doc_id, local party) -> global label like TAXPAYER, EMPLOYER_1, DEPENDENT_2."""
    local: dict[tuple, list[Finding]] = defaultdict(list)
    for d in docs:
        for f in d.findings:
            if f.party:
                local[(d.doc_id, f.party)].append(f)
    if not local:
        return {}

    def is_org(lp: tuple) -> bool:
        p = lp[1]
        if p in ORG_PARTIES:
            return True
        if p.startswith("block_"):
            fs = local[lp]
            return any(f.field == "org_name" for f in fs) and not any(f.field in ("name", "ssn") for f in fs)
        return False

    uf = _UF()
    ident: dict[tuple, set] = {}
    for lp, fs in local.items():
        uf.find(lp)
        keys = set()
        for f in fs:
            if f.field in ("ssn", "ein") and len(norm_value(f.field, f.value)) == 9:
                keys.add(("tin", norm_value(f.field, f.value)))
            elif f.field in ("name", "org_name") and len(norm_key(f.value)) >= 4:
                keys.add(("nm", norm_key(f.value)))
        ident[lp] = keys
    # strong role hints merge across documents
    role_groups = defaultdict(list)
    for lp in local:
        p = lp[1]
        if p in ("taxpayer", "spouse") or p.startswith("dependent_"):
            role_groups[p].append(lp)
    for grp in role_groups.values():
        for lp in grp[1:]:
            uf.union(grp[0], lp)
    # shared identifiers merge (never merge person with org)
    owner: dict[tuple, tuple] = {}
    for lp, keys in ident.items():
        for k in keys:
            kk = (k, is_org(lp))
            if kk in owner:
                uf.union(owner[kk], lp)
            else:
                owner[kk] = lp
    # first name + last name composites -> person full names (W-2 "JOHN Q SMITH" vs 1040 "John Q" / "Smith")
    comp: dict[str, tuple] = {}
    for lp, fs in local.items():
        firsts = [norm_key(f.value) for f in fs if f.field == "first_name"]
        lasts = [norm_key(f.value) for f in fs if f.field == "last_name"]
        for a in firsts:
            for b in lasts:
                comp[f"{a} {b}"] = lp
                comp[f"{b} {a}"] = lp
                comp[f"{a.split()[0]} {b}"] = lp
    for lp, fs in local.items():
        for f in fs:
            if f.field == "name":
                k = norm_key(f.value)
                if k in comp:
                    uf.union(comp[k], lp)
    clusters: dict[tuple, list[tuple]] = defaultdict(list)
    for lp in local:
        clusters[uf.find(lp)].append(lp)

    def cluster_label_base(members: list[tuple]) -> str:
        parts = [m[1] for m in members]
        if "taxpayer" in parts:
            return "TAXPAYER"
        if "spouse" in parts:
            return "SPOUSE"
        deps = sorted(p for p in parts if p.startswith("dependent_"))
        if deps:
            return "DEPENDENT_" + deps[0].split("_")[1]
        if all(is_org(m) for m in members):
            for p in ("business", "employer", "payer", "filer", "trustee", "issuer", "lender", "bank", "firm", "requester"):
                if p in parts:
                    return ORG_LABEL[p]
            return "ORG"
        for p in ("preparer", "designee"):
            if p in parts:
                return PERSON_LABEL[p]
        return "PERSON"

    bases = {root: cluster_label_base(m) for root, m in clusters.items()}
    # no explicit taxpayer: promote the person appearing in the most documents (employee/recipient/borrower)
    if "TAXPAYER" not in bases.values():
        cand = [(len({m[0] for m in clusters[r]}), r) for r, b in bases.items() if b == "PERSON"
                and any(m[1] in ("employee", "recipient", "borrower", "student") for m in clusters[r])]
        if cand:
            cand.sort(reverse=True)
            bases[cand[0][1]] = "TAXPAYER"
    counters: Counter = Counter()
    result: dict[tuple, str] = {}
    singular = {"TAXPAYER", "SPOUSE"} | {b for b in bases.values() if b.startswith("DEPENDENT_")}
    order = sorted(clusters, key=lambda r: (LABEL_RANK.get(bases[r].split("_")[0] if not bases[r].startswith("PREPARER_FIRM") else "PREPARER_FIRM", 99),
                                            min(m[0] for m in clusters[r])))
    used_singular = set()
    for root in order:
        base = bases[root]
        if base in singular and base not in used_singular:
            label = base
            used_singular.add(base)
        elif base in singular:
            counters[base] += 1
            label = f"{base}_{counters[base] + 1}"
        else:
            counters[base] += 1
            label = f"{base}_{counters[base]}"
        for lp in clusters[root]:
            result[lp] = label
    return result


# --------------------------------------------------------------------------- tokens
class Vault:
    """token -> original value mapping (the secret part, stays local)."""

    def __init__(self):
        self.tokens: dict[str, dict] = {}       # token -> {value, field, party, variants}
        self.by_key: dict[tuple, str] = {}
        self.profile: dict = {}                 # PARTY -> {field: value}, used by fill

    def token_for(self, key: tuple, base: str) -> str:
        if key in self.by_key:
            return self.by_key[key]
        name, i = base, 1
        while name in self.tokens:
            i += 1
            name = f"{base}_{i}"
        self.tokens[name] = {"value": None, "field": None, "party": None, "variants": []}
        self.by_key[key] = name
        return name

    @staticmethod
    def _quality(f: Finding) -> int:
        comb = bool(re.fullmatch(r"(?:\S ){2,}\S", f.value.strip()))
        rank = {"field": 4, "profile": 4, "label": 3, "pattern": 2, "address": 2, "known": 1, "ner": 0}
        return rank.get(f.detector, 0) * 2 - (3 if comb else 0)

    def record(self, token: str, f: Finding, party_label: Optional[str]) -> None:
        t = self.tokens[token]
        if f.value not in t["variants"]:
            t["variants"].append(f.value)
        q = self._quality(f)
        if t["value"] is None or q > t.get("_q", -99):
            t["value"] = re.sub(r"(?<=\S) (?=\S(?: |$))", "", f.value) if re.fullmatch(r"(?:\S ){2,}\S", f.value.strip()) else f.value
            t["_q"] = q
        d = digits(t["value"] or "")
        if f.field == "ssn" and len(d) == 9 and not re.search(r"[Xx*]", t["value"]):
            t["value"] = f"{d[:3]}-{d[3:5]}-{d[5:]}"
        elif f.field == "ein" and len(d) == 9 and not re.search(r"[Xx*]", t["value"]):
            t["value"] = f"{d[:2]}-{d[2:]}"
        t["field"] = t["field"] or f.field
        t["party"] = t["party"] or party_label

    def to_json(self) -> dict:
        return {"tokens": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in self.tokens.items()},
                "keys": [[list(k), v] for k, v in self.by_key.items()],
                "profile": self.profile}

    @classmethod
    def from_json(cls, data: dict) -> "Vault":
        v = cls()
        v.tokens = {k: dict(t) for k, t in data.get("tokens", {}).items()}
        v.by_key = {tuple(k): t for k, t in data.get("keys", [])}
        v.profile = data.get("profile") or {}
        return v


def token_base(field: str, value: str, party_label: Optional[str]) -> str:
    suffix = TOKEN_SUFFIX.get(field, field.upper())
    if field == "ssn" and re.search(r"[Xx*\u2022#]", value):
        suffix = "SSN_MASKED"
    if field == "ein" and re.search(r"[Xx*\u2022#]", value):
        suffix = "EIN_MASKED"
    if party_label:
        return f"{party_label}_{suffix}"
    return suffix


def _is_subsequence(part: str, full: str) -> bool:
    it = iter(full)
    return all(c in it for c in part)


def complete_partial_numbers(docs: list[Document]) -> None:
    """OCR sometimes misses digits in comb boxes; map a partial number to the single known full
    number of the same type that contains it (in order), so both get the same token."""
    full: dict[str, dict[str, str]] = defaultdict(dict)
    for d in docs:
        for f in d.findings:
            if f.field in ("ssn", "ein", "routing"):
                dg = digits(f.value)
                if len(dg) == 9 and not re.search(r"[Xx*]", f.value):
                    full[f.field].setdefault(dg, f.value)
    for d in docs:
        for f in d.findings:
            if f.field not in full:
                continue
            dg = digits(f.value)
            if 5 <= len(dg) < 9:          # OCR missed digits
                cands = [v for k, v in full[f.field].items() if _is_subsequence(dg, k)]
            elif 10 <= len(dg) <= 11:     # OCR read a digit twice
                cands = [v for k, v in full[f.field].items() if _is_subsequence(k, dg)]
            else:
                continue
            if len(cands) == 1:
                f.value = cands[0]


def assign_tokens(docs: list[Document], settings: Settings, vault: Optional[Vault] = None) -> Vault:
    vault = vault or Vault()
    complete_partial_numbers(docs)
    labels = assign_party_labels(docs)
    items = []
    for d in docs:
        for f in d.findings:
            pl = labels.get((d.doc_id, f.party)) if f.party else (labels.get(f.ref) if f.ref else None)
            if f.party == "bank" or (f.field == "routing" and not pl):
                pl = "BANK"
            items.append((d, f, pl))

    def order(it):
        d, f, pl = it
        rank = LABEL_RANK.get((pl or "ZZZ").split("_")[0], 50) if pl else 60
        return (rank, -DETECTOR_PRIORITY.get(f.detector, 0), -round(f.confidence, 1), d.doc_id, f.page)

    items.sort(key=order)
    for d, f, pl in items:
        f.key = entity_key(f)
        if not settings.redacts(f.field):
            continue
        tok = vault.token_for(f.key, token_base(f.field, f.value, pl))
        f.token = tok
        vault.record(tok, f, pl)
    return vault

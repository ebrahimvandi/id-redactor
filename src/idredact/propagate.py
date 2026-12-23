"""Known-entity propagation: once an identifier is known (from a labelled field,
a validated pattern, or the user's profile) find every other occurrence of it in
every document, tolerating OCR noise, case, reordering ("SMITH, JOHN Q") and
missing middle initials."""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dfield

from rapidfuzz import fuzz, process

from .boilerplate import Boilerplate
from .models import Finding, Page
from .patterns import digitfix
from .textutil import digits, norm_key

COMMON_WORDS = set("""a an and the of for to in on at by with from or as is are was be it this that your you he she
we they his her our their my me us them i mr mrs ms dr jr sr ii iii iv total amount date tax income state federal
pay paid due balance payment account number name address city zip phone email bank credit card check yes no
see box line form page copy year month day new old north south east west main street road avenue
will may june april august grant rose price young king hall wood long little white brown green black gray
""".split())


@dataclass
class Entity:
    field: str
    value: str
    party: str | None
    kind: str                 # "num" | "name" | "org" | "street" | "email" | "date" | "term"
    norm: str = ""
    tokens: list = dfield(default_factory=list)
    src: tuple | None = None   # (doc_id, party) of the source finding


def build_entities(findings: list[Finding], extra_terms=(), profile_entities=()) -> list[Entity]:
    ents: dict[tuple, Entity] = {}

    def add(e: Entity):
        k = (e.kind, e.norm)
        if e.norm and k not in ents:
            ents[k] = e

    def src_of(item):
        return item if isinstance(item, tuple) else (None, item)

    for item in list(findings) + list(profile_entities):
        doc_id, f = src_of(item)
        if f.confidence < 0.8 and f.detector not in ("profile",):
            continue
        v = f.value.strip()
        n_before = len(ents)
        if f.field in ("ssn", "ein", "routing", "account", "card", "phone", "id"):
            d = digits(v)
            if len(d) >= 6 and not re.search(r"[Xx*]", v):
                add(Entity(f.field, v, f.party, "num", d))
        elif f.field in ("name", "first_name", "last_name"):
            toks = [t for t in norm_key(v).split() if t]
            if toks and sum(len(t) for t in toks) >= 3:
                add(Entity(f.field, v, f.party, "name", " ".join(toks), toks))
        elif f.field == "org_name":
            toks = [t for t in norm_key(v).split() if t]
            core = [t for t in toks if t not in {"INC", "LLC", "CORP", "CO", "LTD", "LP", "LLP", "NA", "THE", "PLLC"}]
            if core and sum(len(t) for t in core) >= 4:
                add(Entity(f.field, v, f.party, "org", " ".join(core), core))
        elif f.field == "street":
            n = norm_key(v)
            if re.match(r"^\d", n) and len(n) >= 8:
                add(Entity(f.field, v, f.party, "street", n, n.split()))
        elif f.field == "email":
            add(Entity(f.field, v, f.party, "email", v.lower().replace(" ", "")))
        elif f.field == "dob":
            d = digits(v)
            if len(d) >= 6:
                add(Entity(f.field, v, f.party, "date", d))
        if len(ents) > n_before and doc_id is not None and f.party:
            list(ents.values())[-1].src = (doc_id, f.party)
    for t in extra_terms:
        if t and t.strip():
            add(Entity("name", t.strip(), None, "term", norm_key(t)))
    return list(ents.values())


def _person_parts(ents: list[Entity]):
    """first/last name parts per party, used to recognise 'JOHN SMITH' when only parts are known."""
    by_party: dict = {}
    for e in ents:
        if e.kind != "name" or not e.party:
            continue
        slot = by_party.setdefault(e.party, {"first": set(), "last": set(), "src": e.src})
        if e.field == "first_name":
            slot["first"].add(e.tokens[0])
        elif e.field == "last_name":
            slot["last"].add(e.tokens[-1])
    return by_party


def _tok_match(a: str, b: str) -> bool:
    if len(a) <= 2 or len(b) <= 2:
        return a.rstrip(".") == b.rstrip(".")
    if a == b:
        return True
    return len(a) >= 4 and fuzz.ratio(a, b) >= 85


class Matcher:
    def __init__(self, ents: list[Entity], bp: Boilerplate):
        self.ents = ents
        self.bp = bp
        self.nums = [e for e in ents if e.kind == "num"]
        self.names = [e for e in ents if e.kind in ("name", "org", "term")]
        self.streets = [e for e in ents if e.kind == "street"]
        self.emails = [e for e in ents if e.kind == "email"]
        self.dates = [e for e in ents if e.kind == "date"]
        self.parts = _person_parts(ents)
        # single-token names safe to match on their own (not common words / form vocabulary)
        # which names can start at a word: only those are compared in full
        self.starts: dict[str, set[int]] = {}
        for i, e in enumerate(self.names):
            if e.kind != "term":
                for var in self._variants(e):
                    if var:
                        self.starts.setdefault(var[0], set()).add(i)
        self.long_starts = [t for t in self.starts if len(t) > 2]
        self.terms = {i for i, e in enumerate(self.names) if e.kind == "term"}
        self._near: dict[str, set[int]] = {}
        self.single: dict[str, Entity] = {}
        for e in self.names:
            if e.kind == "term":
                continue
            for t in e.tokens:
                if len(t) >= 3 and t.lower() not in COMMON_WORDS and not bp.is_vocab(t) and e.kind == "name":
                    self.single.setdefault(t, e)

    @staticmethod
    def _variants(e: Entity) -> list[list[str]]:
        """The orders in which a name may be written."""
        variants = [e.tokens]
        if e.kind == "name" and len(e.tokens) >= 2:
            variants.append([e.tokens[-1]] + e.tokens[:-1])          # SMITH JOHN Q
            if len(e.tokens) >= 3 and len(e.tokens[1].rstrip(".")) == 1:
                variants.append([e.tokens[0], e.tokens[-1]])          # JOHN SMITH (no middle)
                variants.append([e.tokens[-1], e.tokens[0]])
        return variants

    def _starting_at(self, w: str) -> set[int]:
        """Names (by index) with a variant whose first word matches w in the sense of _tok_match."""
        if w not in self._near:
            if len(w) <= 2:
                near = [t for t in self.starts if len(t) <= 3 and _tok_match(w, t)]
            else:
                near = [t for t, _, _ in process.extract(w, self.long_starts, scorer=fuzz.ratio, score_cutoff=85, limit=None)]
                near += [t for t in self.starts if len(t) <= 2 or t == w]
            self._near[w] = {i for t in near if _tok_match(w, t) for i in self.starts[t]}
        return self._near[w]

    # ------------------------------------------------------------------ text scanning
    def scan_text(self, text: str) -> list[tuple[int, int, Entity]]:
        hits: list[tuple[int, int, Entity]] = []
        from .patterns import COMB_PIPE
        t = digitfix(COMB_PIPE.sub(" ", text))
        # numbers
        if self.nums:
            for m in re.finditer(r"\d(?:[ \-.]?\d){5,}", t):
                d = digits(m.group())
                for e in self.nums:
                    if d == e.norm or (len(e.norm) >= 9 and len(d) == len(e.norm) and
                                       sum(a != b for a, b in zip(d, e.norm)) <= 1):
                        hits.append((m.start(), m.end(), e))
                        break
                    # number embedded in a longer run (e.g. "SSN123456789")
                    if len(e.norm) >= 9 and e.norm in d:
                        i = d.index(e.norm)
                        # map digit index back to text positions
                        pos = [k for k, ch in enumerate(m.group()) if ch.isdigit()]
                        hits.append((m.start() + pos[i], m.start() + pos[i + len(e.norm) - 1] + 1, e))
                        break
        # emails
        low = text.lower()
        for e in self.emails:
            for m in re.finditer(re.escape(e.norm).replace("@", r"\s?@\s?"), low):
                hits.append((m.start(), m.end(), e))
        # dates of birth
        for m in re.finditer(r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}", text):
            d = digits(m.group())
            for e in self.dates:
                if d == e.norm:
                    hits.append((m.start(), m.end(), e))
        # streets
        if self.streets:
            n = text.upper()
            for e in self.streets:
                num = e.tokens[0]
                for m in re.finditer(r"(?<!\d)" + re.escape(num) + r"(?!\d)", n):
                    window = n[m.start(): m.start() + len(e.value) + 6]
                    score = fuzz.partial_ratio(e.norm, norm_key(window))
                    if score >= 88:
                        # extend to the end of the matched street words
                        L = len(e.norm.split())
                        words = list(re.finditer(r"\S+", text[m.start():]))
                        if len(words) >= L:
                            end = m.start() + words[L - 1].end()
                            hits.append((m.start(), end, e))
        # names / orgs / terms (token windows)
        words = list(re.finditer(r"[A-Za-z][A-Za-z'\-\.]*|&", text))
        if words and self.names:
            W = [norm_key(w.group()) for w in words]
            W = [w if w else "_" for w in W]
            for i in sorted(self.terms.union(*(self._starting_at(w) for w in set(W)))):
                e = self.names[i]
                if e.kind == "term":
                    for m in re.finditer(r"(?<!\w)" + re.escape(e.value) + r"(?!\w)", text, re.I):
                        hits.append((m.start(), m.end(), e))
                    continue
                for var in self._variants(e):
                    n = len(var)
                    if n == 0:
                        continue
                    for i in range(0, len(W) - n + 1):
                        if all(_tok_match(W[i + k], var[k]) for k in range(n)):
                            if n == 1:
                                w0 = words[i].group()
                                if not w0[:1].isupper() or len(var[0]) < 3:
                                    continue
                                if self.bp.is_vocab(w0) and e.kind != "org":
                                    continue
                            hits.append((words[i].start(), words[i + n - 1].end(), e))
            # composite: known first name next to known last name of the same party
            for party, pr in self.parts.items():
                if not pr["first"] or not pr["last"]:
                    continue
                for i, w in enumerate(W):
                    if w in pr["first"]:
                        for j in (i + 1, i + 2):
                            if j < len(W) and W[j] in pr["last"]:
                                e = Entity("name", text[words[i].start():words[j].end()], party, "name",
                                           " ".join(W[i:j + 1]), W[i:j + 1], src=pr.get("src"))
                                hits.append((words[i].start(), words[j].end(), e))
                    if w in pr["last"] and i + 1 < len(W) and W[i + 1] in pr["first"]:
                        e = Entity("name", text[words[i].start():words[i + 1].end()], party, "name",
                                   " ".join(W[i:i + 2]), W[i:i + 2], src=pr.get("src"))
                        hits.append((words[i].start(), words[i + 1].end(), e))
            # standalone distinctive name tokens ("Dear Mr. Smith")
            for i, w in enumerate(W):
                e = self.single.get(w)
                if e is None:
                    continue
                w0 = words[i].group()
                if not w0[:1].isupper():
                    continue
                hits.append((words[i].start(), words[i].end(), Entity(
                    "last_name" if e.field in ("last_name", "name") and w == e.tokens[-1] else
                    ("first_name" if e.field != "org_name" else "org_name"),
                    w0, e.party, e.kind, w, [w], e.src)))
        return hits

    # ------------------------------------------------------------------ page
    @staticmethod
    def _global_party(p):
        """Only role parties are meaningful across documents; local ones (block_*, payer...) are not."""
        if p and (p in ("taxpayer", "spouse") or p.startswith("dependent_")):
            return p
        return None

    def scan_page(self, page: Page) -> list[Finding]:
        out = []
        for sg in page.segments:
            if sg.boilerplate:
                continue
            for s, e, ent in self.scan_text(sg.text):
                out.append(Finding(field=ent.field, value=sg.text[s:e], page=page.index, boxes=sg.span_boxes(s, e),
                                   detector="known", confidence=0.85, party=self._global_party(ent.party),
                                   segs=((sg.idx, s, e),), ref=ent.src))
        for f in page.fields:
            if f.kind not in ("text", "combobox") or not f.value.strip():
                continue
            hits = []
            for m in re.finditer(r"[^\r\n]+", f.value):      # never match across lines of a multi-line field
                hits += [(m.start() + s, m.start() + e, ent) for s, e, ent in self.scan_text(m.group())]
            for s, e, ent in hits:
                out.append(Finding(field=ent.field, value=f.value[s:e], page=page.index, boxes=[f.rect],
                                   detector="known", confidence=0.85, party=self._global_party(ent.party), widget=f.name,
                                   segs=(("w", s, e),), ref=ent.src))
        return out

"""Synthetic test corpus: real (blank) IRS forms filled with FAKE identities, plus
free-form documents (bank statement, pay stub, letter), rendered as fillable
PDFs, flattened PDFs, noisy scans and perspective-warped phone photos.

Every filled value is recorded as ground truth with its exact position, flagged
``pii`` (must be redacted), ``keep`` (identifying-ish but intentionally kept,
e.g. state) or neither (amounts, descriptions, printed form text: must NOT be
redacted).
"""
from __future__ import annotations

import io
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

FORMS = Path(__file__).parent / "assets" / "irs_forms"

FIRST = ["James", "Maria", "Wei", "Aisha", "Carlos", "Priya", "Dmitri", "Fatima", "Liam", "Sofia", "Kwame", "Yuki",
         "Omar", "Elena", "Mateo", "Hannah", "Rajesh", "Chloe", "Andre", "Nadia", "Tobias", "Ingrid", "Marcus", "Leila"]
LAST = ["Okafor", "Lindqvist", "Ramirez", "Nakamura", "Haddad", "Kowalski", "Petrov", "Abernathy", "Delacroix",
        "Venkataraman", "Oyelaran", "Castellanos", "Whitfield", "Moreau", "Brennan", "Szymanski", "Achterberg"]
CITIES = [("Springfield", "IL", "62704"), ("Columbus", "OH", "43215"), ("Boise", "ID", "83702"),
          ("Tacoma", "WA", "98402"), ("Raleigh", "NC", "27601"), ("Madison", "WI", "53703"),
          ("Tempe", "AZ", "85281"), ("Albany", "NY", "12207"), ("Eugene", "OR", "97401"), ("Plano", "TX", "75093")]
STREETS = ["Maple Ave", "Juniper Ct", "Larkspur Lane", "Holloway Rd", "Cedar Ridge Dr", "Kingsbury St",
           "Willowbrook Blvd", "Ashford Way", "Bramble Path", "Quarry Hill Rd"]
EMPLOYERS = ["Northwind Analytics LLC", "Bluegrass Robotics Inc", "Cobalt Ridge Health Systems",
             "Pinecrest Logistics Corp", "Harborview Dental Group"]
BANKS = ["First Prairie Bank, N.A.", "Meridian Credit Union", "Summit Lake Savings Bank"]
BROKERS = ["Granite Peak Securities LLC", "Alder Street Investments Inc"]
LENDERS = ["Keystone Home Mortgage Inc", "Bayfront Lending Corp"]
OFFICERS = ["Danielle Osei", "Gregor Vasquez", "Mei-Ling Hartono", "Patrick Dunmore", "Ruth Abernethy"]
JOBS = ["Software engineer", "Registered nurse", "Teacher", "Accountant", "Electrician"]


def _ssn(r: random.Random) -> str:
    a = r.choice([x for x in range(1, 900) if x != 666])
    return f"{a:03d}-{r.randint(1, 99):02d}-{r.randint(1, 9999):04d}"


def _ein(r: random.Random) -> str:
    return f"{r.choice([12, 20, 33, 41, 46, 52, 61, 75, 83, 94])}-{r.randint(1000000, 9999999)}"


def _routing(r: random.Random) -> str:
    while True:
        d = [r.randint(0, 9) for _ in range(8)]
        d[0] = r.choice([0, 1, 2, 3])
        s = sum(x * w for x, w in zip(d, [3, 7, 1, 3, 7, 1, 3, 7]))
        c = (10 - s % 10) % 10
        return "".join(map(str, d)) + str(c)


def _phone(r: random.Random) -> str:
    return f"({r.randint(201, 989)}) {r.randint(201, 989)}-{r.randint(1000, 9999)}"


@dataclass
class Org:
    name: str
    ein: str
    street: str
    city: str
    state: str
    zip: str
    phone: str


@dataclass
class Persona:
    seed: int
    first: str
    mi: str
    last: str
    ssn: str
    spouse_first: str
    spouse_mi: str
    spouse_last: str
    spouse_ssn: str
    deps: list
    street: str
    apt: str
    city: str
    state: str
    zip: str
    phone: str
    email: str
    routing: str
    account: str
    ip_pin: str
    occupation: str
    employer: Org
    bank: Org
    broker: Org
    lender: Org
    dob: str


def make_persona(seed: int) -> Persona:
    r = random.Random(seed)
    first, last = r.choice(FIRST), r.choice(LAST)
    sf = r.choice([f for f in FIRST if f != first])
    city, st, zp = r.choice(CITIES)
    orgs = []
    for pool in (EMPLOYERS, BANKS, BROKERS, LENDERS):
        c2, s2, z2 = r.choice(CITIES)
        orgs.append(Org(r.choice(pool), _ein(r), f"{r.randint(100, 9800)} {r.choice(STREETS)}", c2, s2, z2, _phone(r)))
    deps = []
    for i in range(2):
        deps.append({"first": r.choice([f for f in FIRST if f not in (first, sf)]), "last": last, "ssn": _ssn(r),
                     "rel": ["Son", "Daughter"][i]})
    return Persona(seed, first, r.choice("ABCDEFGHJKLMNPRSTW"), last, _ssn(r), sf, r.choice("ABCDEFGHJKLMNPRSTW"),
                   last, _ssn(r), deps, f"{r.randint(10, 9999)} {r.choice(STREETS)}", f"{r.randint(1, 30)}{r.choice('ABCD')}",
                   city, st, zp, _phone(r), f"{first.lower()}.{last.lower()}{r.randint(1, 99)}@examplemail.com",
                   _routing(r), str(r.randint(10 ** 9, 10 ** 12)), f"{r.randint(100000, 999999)}", r.choice(JOBS),
                   *orgs, f"{r.randint(1, 12):02d}/{r.randint(1, 28):02d}/{r.randint(1950, 1995)}")


# --------------------------------------------------------------------------- ground truth
@dataclass
class GT:
    page: int
    field: str
    value: str
    pii: bool
    keep: bool = False
    rects: list = field(default_factory=list)   # page units of the *variant*


def _amount(r: random.Random) -> str:
    v = r.choice([r.randint(12, 999), r.randint(1000, 99999), r.randint(100, 250000)])
    fmt = r.choice(["{:,}", "{:,}.00", "{:,}.{:02d}"])
    return fmt.format(v, r.randint(1, 99)) if "{:02d}" in fmt else fmt.format(v)


def _digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


# Each spec: field name -> (field type, value-fn, pii, keep)
def spec_1040(p: Persona):
    return 0, {
        0: {"f1_14": ("first_name", f"{p.first} {p.mi}", True), "f1_15": ("last_name", p.last, True),
            "f1_16": ("ssn", _digits(p.ssn), True), "f1_17": ("first_name", f"{p.spouse_first} {p.spouse_mi}", True),
            "f1_18": ("last_name", p.spouse_last, True), "f1_19": ("ssn", _digits(p.spouse_ssn), True),
            "f1_20": ("street", p.street, True), "f1_21": ("apt", p.apt, True), "f1_22": ("city", p.city, True),
            "f1_23": ("state", p.state, False, True), "f1_24": ("zip", p.zip, True),
            "f1_31": ("first_name", p.deps[0]["first"], True), "f1_32": ("first_name", p.deps[1]["first"], True),
            "f1_35": ("last_name", p.deps[0]["last"], True), "f1_36": ("last_name", p.deps[1]["last"], True),
            "f1_39": ("ssn", _digits(p.deps[0]["ssn"]), True), "f1_40": ("ssn", _digits(p.deps[1]["ssn"]), True),
            "f1_43": ("relationship", p.deps[0]["rel"], False), "f1_44": ("relationship", p.deps[1]["rel"], False)},
        1: {"f2_37": ("routing", p.routing, True), "f2_38": ("account", p.account, True),
            "f2_45": ("occupation", p.occupation, False, True), "f2_46": ("id", p.ip_pin, True),
            "f2_49": ("phone", p.phone, True), "f2_50": ("email", p.email, True)},
    }, {"amount_pages": {0: 430, 1: 0}, "skip": {"f1_01", "f1_02", "f1_03", "f1_04", "f1_05", "f1_06", "f1_07",
                                                  "f1_08", "f1_09", "f1_10", "f1_11", "f1_12", "f1_13", "f1_25",
                                                  "f1_26", "f1_27", "f1_28", "f1_29", "f1_30", "f2_42", "f2_43",
                                                  "f2_44", "f2_47", "f2_48", "f2_51", "f2_52", "f2_53", "f2_54",
                                                  "f2_55", "f2_56", "f2_39", "f2_41"},
         "amount_min_y": {1: 0}, "amount_max_y": {1: 540}}


def spec_w2(p: Persona):
    e = p.employer
    top = {"f2_01": ("ssn", p.ssn, True), "f2_02": ("ein", e.ein, True),
           "f2_03": ("block", f"{e.name}\n{e.street}\n{e.city}, {e.state} {e.zip}", True),
           "f2_04": ("id", f"{random.Random(p.seed).randint(10000, 99999)}-A", True),
           "f2_05": ("first_name", f"{p.first.upper()} {p.mi}", True), "f2_06": ("last_name", p.last.upper(), True),
           "f2_08": ("block", f"{p.street} APT {p.apt}\n{p.city}, {p.state} {p.zip}", True),
           "f2_32": ("state", p.state, False, True), "f2_33": ("id", f"{e.state} {random.Random(p.seed + 1).randint(1000000, 9999999)}", True)}
    return 2, {2: top}, {"amount_min_y": {2: 60}, "amount_max_y": {2: 340},
                         "skip": {"f2_07", "f2_20", "f2_22", "f2_24", "f2_26", "f2_29", "f2_30", "f2_31", "f2_34", "f2_35"},
                         "mirror": 396}


def spec_1099int(p: Persona):
    b = p.bank
    return 2, {2: {"f2_1": ("block", f"{b.name}\n{b.street}\n{b.city}, {b.state} {b.zip}\n{b.phone}", True),
                   "f2_2": ("ein", b.ein, True), "f2_3": ("ssn", p.ssn, True),
                   "f2_4": ("name", f"{p.first} {p.mi} {p.last}", True), "f2_5": ("street", f"{p.street} Apt {p.apt}", True),
                   "f2_6": ("cityline", f"{p.city}, {p.state} {p.zip}", True),
                   "f2_7": ("account", f"{random.Random(p.seed + 2).randint(10 ** 7, 10 ** 9)}", True),
                   "CalendarYear2_1": ("year", "2026", False)}}, {"amount_min_y": {2: 90}, "amount_max_y": {2: 330},
                                                                 "skip": {"f2_8", "f2_15", "f2_22", "f2_23", "f2_24", "f2_25"}}


def spec_1099nec(p: Persona):
    b = p.broker
    return 2, {2: {"f2_2": ("org_name", b.name, True), "f2_3": ("street", b.street, True), "f2_5": ("city", b.city, True),
                   "f2_6": ("phone", b.phone, True), "f2_7": ("state", b.state, False, True), "f2_9": ("zip", b.zip, True),
                   "f2_10": ("ein", b.ein, True), "f2_11": ("ssn", p.ssn, True),
                   "f2_12": ("name", f"{p.first} {p.last}", True), "f2_13": ("street", p.street, True),
                   "f2_14": ("apt", p.apt, True), "f2_15": ("city", p.city, True), "f2_16": ("state", p.state, False, True),
                   "f2_18": ("zip", p.zip, True), "f2_19": ("account", f"NEC-{random.Random(p.seed + 3).randint(1000, 9999)}", True),
                   "f2_1": ("year", "2026", False)}}, {"amount_min_y": {2: 120}, "amount_max_y": {2: 330},
                                                       "skip": {"f2_4", "f2_8", "f2_17", "f2_22", "f2_23", "f2_29", "f2_30"}}


def spec_1098(p: Persona):
    l = p.lender
    return 2, {2: {"f2_2": ("block", f"{l.name}\n{l.street}\n{l.city}, {l.state} {l.zip}\n{l.phone}", True),
                   "f2_3": ("ein", l.ein, True), "f2_4": ("ssn", p.ssn, True),
                   "f2_5": ("name", f"{p.first} {p.mi} {p.last}", True), "f2_6": ("street", f"{p.street} Apt {p.apt}", True),
                   "f2_7": ("cityline", f"{p.city}, {p.state} {p.zip}", True),
                   "f2_10": ("account", f"{random.Random(p.seed + 4).randint(10 ** 8, 10 ** 10)}", True),
                   "f2_17": ("block", f"{p.street}\n{p.city}, {p.state} {p.zip}", True),
                   "f2_1": ("year", "2026", False), "f2_13": ("date", "04/15/2019", False)}},\
        {"amount_min_y": {2: 110}, "amount_max_y": {2: 330}, "skip": {"f2_8", "f2_9", "f2_18"}}


def spec_schc(p: Persona):
    return 0, {0: {"f1_1": ("name", f"{p.first} {p.mi} {p.last}", True), "f1_2": ("ssn", p.ssn, True),
                   "f1_3": ("desc", "Freelance data analysis consulting", False), "f1_4": ("code", "541600", False),
                   "f1_5": ("org_name", f"{p.last} Data Studio LLC", True), "f1_6": ("ein", _digits(_ein(random.Random(p.seed + 5))), True),
                   "f1_7": ("street", "77 Commerce Park Dr", True), "f1_8": ("apt", "Suite 210", True),
                   "f1_9": ("city", p.city, True), "f1_10": ("state", p.state, False, True), "f1_11": ("zip", p.zip, True)}},\
        {"amount_min_y": {0: 280, 1: 0}, "amount_max_y": {0: 760}, "skip": {"f1_12"}}


def spec_schb(p: Persona):
    return 0, {0: {"f1_01": ("name", f"{p.first} {p.mi} & {p.spouse_first} {p.spouse_mi} {p.last}", True),
                   "f1_02": ("ssn", p.ssn, True),
                   "f1_03": ("org_name", p.bank.name, True), "f1_04": ("amount", "1,284.00", False),
                   "f1_05": ("org_name", p.broker.name, True), "f1_06": ("amount", "312.55", False)}},\
        {"amount_min_y": {0: 9999}, "skip": set()}


def spec_w9(p: Persona):
    s = _digits(p.ssn)
    return 0, {0: {"f1_01": ("name", f"{p.first} {p.mi} {p.last}", True), "f1_07": ("street", f"{p.street}, Apt {p.apt}", True),
                   "f1_08": ("cityline", f"{p.city}, {p.state} {p.zip}", True),
                   "f1_09": ("block", f"{p.broker.name}\n{p.broker.street}\n{p.broker.city}, {p.broker.state} {p.broker.zip}", True),
                   "f1_10": ("account", f"{random.Random(p.seed + 6).randint(10 ** 6, 10 ** 8)}", True),
                   "f1_11": ("ssn", s[:3], True), "f1_12": ("ssn", s[3:5], True), "f1_13": ("ssn", s[5:], True)}},\
        {"amount_min_y": {0: 9999}, "skip": set()}


SPECS = {"f1040": spec_1040, "fw2": spec_w2, "f1099int": spec_1099int, "f1099nec": spec_1099nec,
         "f1098": spec_1098, "f1040sc": spec_schc, "f1040sb": spec_schb, "fw9": spec_w9}


def fill_form(form: str, p: Persona) -> tuple[bytes, list[GT]]:
    first_page, pages, opts = SPECS[form](p)
    src = pymupdf.open(FORMS / f"{form}.pdf")
    keep_pages = sorted(pages.keys() | set(opts.get("amount_pages", {}).keys()) | {first_page})
    doc = pymupdf.open()
    for pg in keep_pages:
        doc.insert_pdf(src, from_page=pg, to_page=pg)
    r = random.Random(p.seed * 31 + len(form))
    gts: list[GT] = []
    mirror = opts.get("mirror")
    for new_i, pg in enumerate(keep_pages):
        page = doc[new_i]
        mapping = pages.get(pg, {})
        widgets = list(page.widgets())
        by_short = {w.field_name.split(".")[-1].split("[")[0]: w for w in widgets}
        top_rects = {k: w.rect for k, w in by_short.items()}
        for w in widgets:
            short = w.field_name.split(".")[-1].split("[")[0]
            spec = mapping.get(short)
            if spec is None and mirror:
                # bottom copy of a two-up form: same role as the field 'mirror' points above
                for k, rr in top_rects.items():
                    if abs(rr.x0 - w.rect.x0) < 1 and abs(rr.y0 + mirror - w.rect.y0) < 1:
                        if k in mapping:
                            spec = mapping[k]
                        elif k in opts.get("skip", set()):
                            short = k
                        break
            if w.field_type != pymupdf.PDF_WIDGET_TYPE_TEXT:
                continue
            if spec is not None:
                fld, val, pii = spec[0], spec[1], spec[2]
                keep = len(spec) > 3 and spec[3]
            else:
                if short in opts.get("skip", set()):
                    continue
                miny = opts.get("amount_min_y", {}).get(pg, opts.get("amount_pages", {}).get(pg, 0))
                maxy = opts.get("amount_max_y", {}).get(pg, 10 ** 6)
                if mirror and w.rect.y0 > mirror:
                    miny, maxy = miny + mirror, maxy + mirror
                if not (miny <= w.rect.y0 <= maxy) or 0 < w.text_maxlen < 5:
                    continue
                if any(x in short for x in ("Year",)):
                    continue
                fld, val, pii, keep = "amount", _amount(r), False, False
            if 0 < w.text_maxlen < len(val):
                val = val[: w.text_maxlen]
            w.field_value = val
            w.update()
            gts.append(GT(page=new_i, field=fld, value=val, pii=pii, keep=keep, rects=[tuple(w.rect)]))
    data = doc.tobytes(garbage=3, deflate=True)
    # exact text extents after flattening
    flat = pymupdf.open("pdf", data)
    flat.bake()
    for g in gts:
        pg = flat[g.page]
        clip = pymupdf.Rect(g.rects[0])
        words = [w for w in pg.get_text("words", clip=clip + (-1, -1, 1, 1))
                 if clip.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                 and (min(w[3], clip.y1) - max(w[1], clip.y0)) >= 0.6 * (w[3] - w[1])]
        lines: dict = {}
        for w in words:
            lines.setdefault(round((w[1] + w[3]) / 2 / 3), []).append(w)
        rects = []
        for ws in lines.values():
            rects.append((min(w[0] for w in ws), min(w[1] for w in ws), max(w[2] for w in ws), max(w[3] for w in ws)))
        if rects:
            g.rects = rects
    return data, gts


def blank_words(pdf_bytes: bytes) -> list[GT]:
    """Printed form text (labels/instructions) as non-PII ground truth."""
    doc = pymupdf.open("pdf", pdf_bytes)
    out = []
    for i, pg in enumerate(doc):
        wrects = [w.rect for w in pg.widgets()]
        for w in pg.get_text("words"):
            r = pymupdf.Rect(w[:4])
            if any(r.intersects(x) for x in wrects):
                continue
            out.append(GT(page=i, field="printed", value=w[4], pii=False, rects=[tuple(w[:4])]))
    return out


# --------------------------------------------------------------------------- free-form documents
def _textdoc(lines: list[tuple], size=(612, 792)) -> tuple[bytes, list[GT]]:
    """lines: (x, y, text, fontsize, font, pii, field, keep)"""
    doc = pymupdf.open()
    pg = doc.new_page(width=size[0], height=size[1])
    gts = []
    for x, y, text, fs, font, pii, fld, keep in lines:
        pg.insert_text((x, y), text, fontsize=fs, fontname=font)
        if fld is None:
            continue
        w = pymupdf.get_text_length(text, fontname=font, fontsize=fs)
        gts.append(GT(page=0, field=fld, value=text, pii=pii, keep=keep, rects=[(x, y - fs * 0.8, x + w, y + fs * 0.22)]))
    pg.draw_line((40, 150), (572, 150), color=(0.3, 0.3, 0.3), width=0.8)
    return doc.tobytes(), gts


def bank_statement(p: Persona) -> tuple[bytes, list[GT]]:
    r = random.Random(p.seed + 77)
    b = p.bank
    acct = f"{r.randint(10 ** 9, 10 ** 10 - 1)}"
    L = [(40, 50, b.name, 16, "hebo", True, "org_name", False),
         (40, 66, f"{b.street}, {b.city}, {b.state} {b.zip}", 9, "helv", True, "address", False),
         (40, 92, f"{p.first} {p.mi} {p.last}", 11, "helv", True, "name", False),
         (40, 106, f"{p.street} Apt {p.apt}", 11, "helv", True, "street", False),
         (40, 120, f"{p.city}, {p.state} {p.zip}", 11, "helv", True, "cityline", False),
         (360, 92, "Statement Period: 11/01/2026 - 11/30/2026", 9, "helv", False, "text", False),
         (360, 106, "Account Number:", 9, "helv", False, "text", False),
         (360 + pymupdf.get_text_length("Account Number: ", fontname="helv", fontsize=9), 106, acct, 9, "helv", True, "account", False),
         (360, 120, "Customer Service:", 9, "helv", False, "text", False),
         (360 + pymupdf.get_text_length("Customer Service: ", fontname="helv", fontsize=9), 120, b.phone, 9, "helv", True, "phone", False),
         (40, 175, "Date        Description                                   Amount        Balance", 10, "hebo", False, None, False)]
    bal = r.randint(2000, 9000)
    y = 195
    for i in range(10):
        amt = r.randint(5, 900) + r.randint(0, 99) / 100
        desc = r.choice(["GROCERY MART #221", "CITY WATER UTIL", "PAYROLL DEPOSIT", "COFFEE HOUSE", "ONLINE TRANSFER",
                         "GAS STATION 77", "PHARMACY 14", "INTEREST PAYMENT"])
        bal += amt if "PAYROLL" in desc or "INTEREST" in desc else -amt
        L.append((40, y, f"11/{i * 3 + 1:02d}", 10, "cour", False, "text", False))
        L.append((110, y, desc, 10, "cour", False, "text", False))
        L.append((390, y, f"{amt:,.2f}", 10, "cour", False, "amount", False))
        L.append((480, y, f"{bal:,.2f}", 10, "cour", False, "amount", False))
        y += 18
    L.append((40, y + 30, f"Questions? Call {b.phone} or write to us at the address above.", 9, "helv", True, None, False))
    L.append((40, y + 50, "Interest earned year to date: " + f"{r.randint(10, 400)}.{r.randint(10, 99)}", 9, "helv", False, "text", False))
    data, gts = _textdoc(L)
    # the phone inside the footer sentence
    msg = f"Questions? Call {b.phone} or write to us at the address above."
    x0 = 40 + pymupdf.get_text_length("Questions? Call ", fontname="helv", fontsize=9)
    gts.append(GT(0, "phone", b.phone, True, False, [(x0, y + 30 - 7.2, x0 + pymupdf.get_text_length(b.phone, fontname="helv", fontsize=9), y + 32)]))
    return data, gts


def paystub(p: Persona) -> tuple[bytes, list[GT]]:
    r = random.Random(p.seed + 99)
    e = p.employer
    gross = r.randint(2500, 9000)
    L = [(40, 50, e.name, 15, "hebo", True, "org_name", False),
         (40, 64, f"{e.street}  {e.city}, {e.state} {e.zip}", 9, "helv", True, "address", False),
         (420, 50, "EARNINGS STATEMENT", 12, "hebo", False, "text", False),
         (40, 100, "Employee:", 10, "hebo", False, "text", False),
         (110, 100, f"{p.first} {p.last}", 10, "helv", True, "name", False),
         (40, 115, "SSN:", 10, "hebo", False, "text", False),
         (110, 115, f"XXX-XX-{p.ssn[-4:]}", 10, "helv", True, "ssn", False),
         (40, 130, "Employee ID:", 10, "hebo", False, "text", False),
         (110, 130, f"E{r.randint(10000, 99999)}", 10, "helv", True, "id", False),
         (330, 100, "Pay Date: 12/15/2026", 10, "helv", False, "text", False),
         (330, 115, "Pay Period: 12/01/2026 - 12/14/2026", 10, "helv", False, "text", False),
         (330, 130, f"Direct Deposit: ****{p.account[-4:]}", 10, "helv", True, None, False),
         (40, 175, "Earnings              Rate        Hours        Current          YTD", 10, "hebo", False, None, False)]
    y = 195
    for name in ("Regular", "Overtime", "Holiday"):
        cur = r.randint(100, gross)
        L += [(40, y, name, 10, "cour", False, "text", False),
              (330, y, f"{cur:,.2f}", 10, "cour", False, "amount", False),
              (440, y, f"{cur * 24:,.2f}", 10, "cour", False, "amount", False)]
        y += 16
    y += 10
    for name in ("Federal Income Tax", "Social Security", "Medicare", f"{p.state} State Income Tax", "401(k)"):
        cur = r.randint(20, 800)
        L += [(40, y, name, 10, "cour", False, "text", False),
              (330, y, f"{cur:,.2f}", 10, "cour", False, "amount", False)]
        y += 16
    data, gts = _textdoc(L)
    x0 = 330 + pymupdf.get_text_length("Direct Deposit: ", fontname="helv", fontsize=10)
    gts.append(GT(0, "account", f"****{p.account[-4:]}", True, False,
                  [(x0, 130 - 8, x0 + pymupdf.get_text_length(f"****{p.account[-4:]}", fontname="helv", fontsize=10), 132.2)]))
    return data, gts


def letter(p: Persona) -> tuple[bytes, list[GT]]:
    r = random.Random(p.seed + 5)
    L = [(60, 70, p.lender.name, 13, "tibo", True, "org_name", False),
         (60, 84, f"{p.lender.street}, {p.lender.city}, {p.lender.state} {p.lender.zip}", 9, "tiro", True, "address", False),
         (60, 130, "December 12, 2026", 11, "tiro", False, "text", False),
         (60, 160, f"{p.first} {p.last}", 11, "tiro", True, "name", False),
         (60, 174, f"{p.street}", 11, "tiro", True, "street", False),
         (60, 188, f"{p.city}, {p.state} {p.zip}", 11, "tiro", True, "cityline", False),
         (60, 225, f"Dear {p.first} {p.last},", 11, "tiro", True, None, False),
         (60, 250, f"Your 2026 escrow analysis shows a shortage of ${r.randint(100, 900)}.{r.randint(10, 99)}.", 11, "tiro", False, "text", False),
         (60, 266, f"Your new monthly payment of ${r.randint(1500, 3500)}.{r.randint(10, 99)} begins on February 1, 2027.", 11, "tiro", False, "text", False),
         (60, 282, f"If you have questions, please call us at {p.lender.phone}.", 11, "tiro", True, None, False),
         (60, 298, "Your escrow specialist, " + OFFICERS[p.seed % len(OFFICERS)] + ", can help Monday to Friday.", 11, "tiro", False, None, False),
         (60, 320, "Sincerely,", 11, "tiro", False, "text", False),
         (60, 340, "Escrow Department", 11, "tiro", False, "text", False)]
    data, gts = _textdoc(L)
    off = OFFICERS[p.seed % len(OFFICERS)]
    x0 = 60 + pymupdf.get_text_length("Your escrow specialist, ", fontname="tiro", fontsize=11)
    gts.append(GT(0, "name", off, True, False, [(x0, 298 - 8.8, x0 + pymupdf.get_text_length(off, fontname="tiro", fontsize=11), 300.4)]))
    gts.append(GT(0, "text", "can help Monday to Friday.", False, False, []))
    nm = f"{p.first} {p.last}"
    x0 = 60 + pymupdf.get_text_length("Dear ", fontname="tiro", fontsize=11)
    gts.append(GT(0, "name", nm, True, False, [(x0, 225 - 8.8, x0 + pymupdf.get_text_length(nm, fontname="tiro", fontsize=11), 227.4)]))
    x0 = 60 + pymupdf.get_text_length("If you have questions, please call us at ", fontname="tiro", fontsize=11)
    gts.append(GT(0, "phone", p.lender.phone, True, False,
                  [(x0, 282 - 8.8, x0 + pymupdf.get_text_length(p.lender.phone, fontname="tiro", fontsize=11), 284.4)]))
    return data, gts


FREEFORM = {"bank_statement": bank_statement, "paystub": paystub, "letter": letter}


# --------------------------------------------------------------------------- variants
def flatten(pdf: bytes) -> bytes:
    d = pymupdf.open("pdf", pdf)
    d.bake()
    return d.tobytes(garbage=3, deflate=True)


def _render(pdf: bytes, dpi: int) -> list[np.ndarray]:
    d = pymupdf.open("pdf", pdf)
    out = []
    for pg in d:
        pix = pg.get_pixmap(dpi=dpi, alpha=False)
        out.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy())
    return out


def _xform_rect(rect, M):
    x0, y0, x1, y1 = rect
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], dtype=float)
    q = pts @ M.T
    if M.shape[0] == 3:
        q = q[:, :2] / q[:, 2:3]
    return (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))


def scan_variant(pdf: bytes, gts: list[GT], seed: int, dpi: int = 200) -> tuple[list[np.ndarray], list[GT]]:
    r = np.random.default_rng(seed)
    imgs = _render(pdf, dpi)
    s = dpi / 72
    out_imgs, out_gts = [], []
    Ms = []
    for img in imgs:
        h, w = img.shape[:2]
        ang = float(r.uniform(-0.8, 0.8))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        rot = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
        noisy = np.clip(rot.astype(np.int16) + r.normal(0, 7, rot.shape).astype(np.int16), 0, 255).astype(np.uint8)
        noisy = cv2.GaussianBlur(noisy, (3, 3), 0.6)
        ok, enc = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 72])
        out_imgs.append(cv2.imdecode(enc, cv2.IMREAD_UNCHANGED))  # channel order preserved (RGB in, RGB out)
        Ms.append(M @ np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]]))
    for g in gts:
        M = Ms[g.page]
        out_gts.append(GT(g.page, g.field, g.value, g.pii, g.keep, [_xform_rect(rr, M) for rr in g.rects]))
    return out_imgs, out_gts


def photo_variant(pdf: bytes, gts: list[GT], seed: int, dpi: int = 170) -> tuple[list[np.ndarray], list[GT]]:
    r = np.random.default_rng(seed)
    imgs = _render(pdf, dpi)
    s = dpi / 72
    out_imgs, Hs = [], []
    for img in imgs:
        h, w = img.shape[:2]
        pad = int(0.04 * w)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jit = r.uniform(-0.025, 0.025, (4, 2)) * [w, h]
        dst = np.float32(src + jit + pad)
        H = cv2.getPerspectiveTransform(src, dst)
        W2, H2 = w + 2 * pad, h + 2 * pad
        warped = cv2.warpPerspective(img, H, (W2, H2), borderValue=(90, 85, 80))
        # uneven lighting
        yy, xx = np.mgrid[0:H2, 0:W2]
        light = 0.82 + 0.18 * np.cos((xx / W2 - r.uniform(0.2, 0.8)) * 2.2) * np.cos((yy / H2 - 0.5) * 1.6)
        lit = np.clip(warped.astype(np.float32) * light[..., None] + r.normal(0, 5, warped.shape), 0, 255).astype(np.uint8)
        out_imgs.append(lit)
        Hs.append(H @ np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]]))
    out_gts = [GT(g.page, g.field, g.value, g.pii, g.keep, [_xform_rect(rr, Hs[g.page]) for rr in g.rects]) for g in gts]
    return out_imgs, out_gts


def images_to_pdf(imgs: list[np.ndarray], dpi: int) -> bytes:
    doc = pymupdf.open()
    for img in imgs:
        h, w = img.shape[:2]
        pg = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=80)
        pg.insert_image(pg.rect, stream=buf.getvalue())
    return doc.tobytes()


def build_corpus(out: Path, seeds=(1,), forms=None, variants=("fillable", "flat", "scan", "photo"),
                 freeform=True) -> dict:
    """Write the corpus to ``out`` and return the ground truth index {relative file: [GT...]}."""
    out.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    forms = forms or list(SPECS)
    for seed in seeds:
        p = make_persona(seed)
        items = []
        for f in forms:
            data, gts = fill_form(f, p)
            items.append((f, data, gts, blank_words(data)))
        if freeform:
            for name, fn in FREEFORM.items():
                data, gts = fn(p)
                items.append((name, data, gts, []))
        for name, data, gts, printed in items:
            all_gt = gts + printed
            for v in variants:
                if v == "fillable":
                    if name not in SPECS:
                        continue
                    rel = f"s{seed}_{name}_fillable.pdf"
                    (out / rel).write_bytes(data)
                    index[rel] = {"units": "pt", "gt": [asdict(g) for g in all_gt]}
                elif v == "flat":
                    rel = f"s{seed}_{name}_flat.pdf"
                    (out / rel).write_bytes(flatten(data))
                    index[rel] = {"units": "pt", "gt": [asdict(g) for g in all_gt]}
                elif v == "scan":
                    imgs, g2 = scan_variant(flatten(data), all_gt, seed * 100 + sum(map(ord, name)) % 97)
                    if len(imgs) == 1:
                        rel = f"s{seed}_{name}_scan.png"
                        Image.fromarray(imgs[0]).save(out / rel)
                        index[rel] = {"units": "px", "gt": [asdict(g) for g in g2]}
                    else:  # multi-page scans become an image-only PDF
                        rel = f"s{seed}_{name}_scan.pdf"
                        (out / rel).write_bytes(images_to_pdf(imgs, 200))
                        g3 = [GT(g.page, g.field, g.value, g.pii, g.keep, [tuple(x * 72 / 200 for x in rr) for rr in g.rects]) for g in g2]
                        index[rel] = {"units": "pt", "gt": [asdict(g) for g in g3]}
                elif v == "photo":
                    imgs, g2 = photo_variant(flatten(data), all_gt, seed * 7 + sum(map(ord, name)) % 91)
                    for i, img in enumerate(imgs):
                        rel = f"s{seed}_{name}_photo" + (f"_p{i + 1}" if len(imgs) > 1 else "") + ".jpg"
                        Image.fromarray(img).save(out / rel, quality=88)
                        index[rel] = {"units": "px", "gt": [asdict(GT(0, g.field, g.value, g.pii, g.keep, g.rects)) for g in g2 if g.page == i]}
    (out / "_ground_truth.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index

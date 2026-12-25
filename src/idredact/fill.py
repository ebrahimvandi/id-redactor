"""Re-identification: put the real identifiers back into documents the LLM produced.

Two mechanisms:
1. Token replacement - every ``[[TOKEN]]`` (also ``[TOKEN]``, ``{{TOKEN}}``, ``<<TOKEN>>`` or the bare
   ``TAXPAYER_SSN`` form) is replaced by its vault value in text files, Word, Excel, PDFs (form
   fields and page text) and images.
2. Slot filling - identity fields the LLM left blank on forms ("Your first name and middle
   initial", "Your social security number", "Home address", "Routing number" ...) are recognised
   from their printed labels, using the same form knowledge as the redactor, and filled from the
   private profile.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pymupdf
from PIL import Image, ImageDraw
from rapidfuzz import fuzz

from . import boilerplate, safety
from .config import Settings
from .detect import PageDetector
from .forms import NONE, ROWVAL, SINGLE
from .ingest import IMAGE_EXT, load_document
from .resolve import Vault
from .store import find_vault, load_vault

log = logging.getLogger(__name__)

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".html", ".htm", ".xml", ".yaml", ".yml",
            ".tex", ".rtf", ".log"}
TOKEN_RX = re.compile(r"\[\[\s*([A-Z][A-Z0-9_]*)\s*\]\]|\{\{\s*([A-Z][A-Z0-9_]*)\s*\}\}|<<\s*([A-Z][A-Z0-9_]*)\s*>>|"
                      r"\[\s*([A-Z][A-Z0-9_]*_[A-Z0-9_]+)\s*\]|<\s*([A-Z][A-Z0-9_]*_[A-Z0-9_]+)\s*>|"
                      r"(?<![A-Za-z0-9_\[{<])([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?![A-Za-z0-9_\]}>])")
PARTY_OF = {"taxpayer": "TAXPAYER", "spouse": "SPOUSE", "bank": "BANK", "employee": "TAXPAYER",
            "recipient": "TAXPAYER", "borrower": "TAXPAYER", "student": "TAXPAYER", "business": "BUSINESS"}
DIGIT_FIELDS = {"ssn", "ein", "routing", "account", "phone", "zip", "id"}


@dataclass
class FileReport:
    file: str
    output: str = ""
    tokens_replaced: int = 0
    slots_filled: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    empty_slots: list = field(default_factory=list)
    error: Optional[str] = None


class Resolver:
    """token / (party, field) -> real value."""

    def __init__(self, vault: Vault, profile: dict):
        self.vault = vault
        self.profile = profile or {}
        self.tokens = {k: v.get("value") for k, v in vault.tokens.items()}

    def _p(self, party: str, fld: str) -> Optional[str]:
        return (self.profile.get(party) or {}).get(fld)

    def full_name(self, party: str) -> Optional[str]:
        if self._p(party, "name") and party not in ("TAXPAYER",):
            return self._p(party, "name")
        f, l = self._p(party, "first_name"), self._p(party, "last_name")
        if f and l:
            return f"{f} {l}"
        return self._p(party, "name")

    def names_on_return(self) -> Optional[str]:
        if self._p("TAXPAYER", "name"):
            return self._p("TAXPAYER", "name")
        t = self.full_name("TAXPAYER")
        sf, sl = self._p("SPOUSE", "first_name"), self._p("SPOUSE", "last_name")
        tf, tl = self._p("TAXPAYER", "first_name"), self._p("TAXPAYER", "last_name")
        if t and sf and sl and tf and tl:
            return f"{tf} & {sf} {tl}" if sl.upper() == tl.upper() else f"{t} & {sf} {sl}"
        return t

    def token(self, name: str) -> Optional[str]:
        name = name.strip().upper()
        if name in self.tokens and self.tokens[name] is not None:
            return self.tokens[name]
        m = re.fullmatch(r"([A-Z]+(?:_\d+)?)_(.+)", name)
        if not m:
            return None
        party, suf = m.group(1), m.group(2)
        if suf in ("FULL_NAME", "NAME"):
            return self.full_name(party)
        if suf in ("NAMES", "NAMES_ON_RETURN", "JOINT_NAME", "JOINT_NAMES"):
            return self.names_on_return()
        simple = {"FIRST_NAME": "first_name", "LAST_NAME": "last_name", "SSN": "ssn", "ADDRESS": "street",
                  "STREET": "street", "APT": "apt", "CITY": "city", "STATE": "state", "ZIP": "zip",
                  "PHONE": "phone", "EMAIL": "email", "DOB": "dob", "ROUTING": "routing", "ACCOUNT": "account",
                  "EIN": "ein", "OCCUPATION": "occupation", "IP_PIN": "id", "ID": "id", "COUNTRY": "country"}
        if suf in simple:
            return self._p(party, simple[suf])
        if suf in ("CITY_STATE_ZIP", "CSZ"):
            c, s, z = self._p(party, "city"), self._p(party, "state"), self._p(party, "zip")
            return ", ".join(x for x in [c, " ".join(y for y in [s, z] if y)] if x) or None
        if suf in ("FULL_ADDRESS", "MAILING_ADDRESS"):
            st, ap = self._p(party, "street"), self._p(party, "apt")
            csz = self.token(f"{party}_CITY_STATE_ZIP")
            line1 = " ".join(x for x in [st, ap] if x)
            return ", ".join(x for x in [line1, csz] if x) or None
        if suf == "SSN_LAST4":
            s = self._p(party, "ssn")
            return re.sub(r"\D", "", s)[-4:] if s else None
        return None

    def slot(self, fld: str, party: Optional[str], label_norm: str = "") -> Optional[str]:
        if label_norm.startswith("foreign"):
            return None   # foreign-address boxes stay blank unless the LLM filled them
        P = PARTY_OF.get(party or "", None)
        if party and party.startswith("dependent_"):
            P = "DEPENDENT_" + party.split("_")[1]
        elif party and P is None:
            return None   # preparer / firm / designee / payer / employer: not ours to fill
        if fld in ("routing", "account") and P in (None, "TAXPAYER"):
            P = "BANK"
        if P is None:
            P = "TAXPAYER"
        if fld == "name":
            if "shown on" in label_norm:
                return self.names_on_return()
            return self.full_name(P)
        if fld == "first_name":
            v = self._p(P, "first_name")
            if not v and self._p(P, "name"):
                v = " ".join(self._p(P, "name").split()[:-1])
            return v
        if fld == "last_name":
            v = self._p(P, "last_name")
            if not v and self._p(P, "name"):
                v = self._p(P, "name").split()[-1]
            return v
        if fld == "cityline":
            return self.token(f"{P}_CITY_STATE_ZIP")
        if fld in ("address",):
            return self.token(f"{P}_FULL_ADDRESS")
        return self._p(P, fld)

    def replace_text(self, text: str, markup: bool = False) -> tuple[str, int, list]:
        """markup: the text is HTML or may contain it. Tokens in web addresses and tags are left alone (see safety)."""
        n, unresolved = 0, []
        blocked = safety.blocked_spans(text, [m.span() for m in TOKEN_RX.finditer(text)], markup)

        def sub(m):
            nonlocal n
            name = next(g for g in m.groups() if g)
            bare = m.group(6) is not None
            val = self.token(name)
            if val is None:
                if not bare:
                    unresolved.append(name)
                return m.group(0)
            if m.start() in blocked:
                unresolved.append(f"{name} (in a web link, left out for your safety)")
                return m.group(0)
            n += 1
            return val

        return TOKEN_RX.sub(sub, text), n, unresolved


def format_for_field(value: str, fld: str, maxlen: int = 0) -> str:
    v = value
    numeric_like = bool(re.fullmatch(r"[\d\-\s().]+", v or ""))
    if maxlen and len(v) > maxlen and (fld in DIGIT_FIELDS or numeric_like):
        v = re.sub(r"\D", "", v)
    if maxlen and len(v) > maxlen:
        v = v[:maxlen]
    return v


# --------------------------------------------------------------------------- PDFs
def _token_like_partial(v: str) -> bool:
    return bool(re.fullmatch(r"\s*\[\[?[A-Z_0-9]*\]?\]?\s*", v)) and "[" in v


def fill_pdf(src: Path, dst: Path, R: Resolver, settings: Settings) -> FileReport:
    rep = FileReport(file=str(src), output=str(dst))
    doc = pymupdf.open(src)
    safety.disarm_pdf(doc)
    # (1) understand the layout (labels, field labels) with the redactor's own detector
    parsed = load_document(src, src.parent, Settings(use_ner=False))
    bp = boilerplate.load()
    for page in parsed.pages:
        p = doc[page.index]
        det = PageDetector(page, bp, Settings(use_ner=False))
        det.run()
        widgets = {w.field_name: w for w in (p.widgets() or [])}
        filled_rects = []
        # (1a) form fields: tokens + blank identity slots
        for f in page.fields:
            w = widgets.get(f.name)
            if w is None or f.kind not in ("text", "combobox"):
                continue
            val = str(w.field_value or "")
            if val.strip() and not _token_like_partial(val):
                new, n, unres = R.replace_text(val)
                rep.unresolved += unres
                if n:
                    w.field_value = format_for_field(new, "", w.text_maxlen or 0)
                    w.update()
                    rep.tokens_replaced += n
                continue
            li = det._field_label(f)
            if li is None or li.hit.rule.layout == NONE or not li.hit.rule.field:
                continue
            rule = li.hit.rule
            party = det._resolve_party(li, f.rect)
            if rule.layout == ROWVAL:
                party = det._dependent_header(f.rect) or party
            fld = {"block": "address", "cityline": "cityline"}.get(rule.field, rule.field)
            if fld in ("signature", "occupation") and not settings.redacts(fld):
                continue
            value = R.slot(fld, party, li.hit.norm)
            slot_name = f"{li.hit.norm} [{party or '-'}]"
            if not value:
                rep.empty_slots.append(slot_name)
                continue
            if fld in ("ssn", "ein") and 0 < (w.text_maxlen or 0) < 9:
                # TIN split across boxes (W-9: 3 + 2 + 4): spread the digits over same-row sibling fields
                digs = re.sub(r"\D", "", value)
                group = [w] + [widgets[o.name] for o in sorted(page.fields, key=lambda o: o.rect[0])
                               if o.name in widgets and o is not f and o.rect[0] > f.rect[0]
                               and o.rect[0] - f.rect[2] < 60 and abs(o.rect[1] - f.rect[1]) < 3
                               and 0 < o.maxlen < 9 and not o.value.strip()]
                pos = 0
                for g in group:
                    if pos >= len(digs):
                        break
                    g.field_value = digs[pos:pos + g.text_maxlen]
                    g.update()
                    pos += g.text_maxlen
                filled_rects.append(f.rect)
                rep.slots_filled.append({"slot": slot_name, "field": fld, "page": page.index + 1,
                                         "widget": f.name.split(".")[-1], "split": len(group)})
                continue
            w.field_value = format_for_field(value, fld, w.text_maxlen or 0)
            w.update()
            filled_rects.append(f.rect)
            rep.slots_filled.append({"slot": slot_name, "field": fld, "page": page.index + 1,
                                     "widget": f.name.split(".")[-1]})
        # (1b) tokens in page text: erase the token (and the black box around it), then write the value
        todo = []
        for text, rect in _page_tokens(p):
            new, n, unres = R.replace_text(text)
            rep.unresolved += unres
            if n:
                todo.append((_token_box(p, rect), rect, new))
                rep.tokens_replaced += n
        if todo:
            for box, rect, new in todo:
                p.add_redact_annot(box, fill=(1, 1, 1), cross_out=False)
            p.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                               graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
            for box, rect, new in todo:
                _write_value(p, box, rect, new)
        # (1c) blank identity slots on flat forms (no widgets on the page)
        if not page.fields:
            for li in det.labels:
                rule = li.hit.rule
                if rule.layout not in (SINGLE, ROWVAL) or not rule.field or rule.field in ("signature", "occupation"):
                    continue
                region, found_bottom, cell = det._below_region(li, 1)
                if not found_bottom or region[3] - li.bbox[3] < 0.8 * li.seg.height:
                    continue
                if any(det._collect(region, True)) or det._row_right(li, False):
                    continue
                value = R.slot(rule.field, li.party, li.hit.norm)
                if not value:
                    rep.empty_slots.append(f"{li.hit.norm} [{li.party or '-'}]")
                    continue
                fs = min(10.0, max(6.0, (region[3] - li.bbox[3]) * 0.7))
                x = max(region[0] + 2, li.bbox[0])
                y = min(region[3] - 2, li.bbox[3] + fs * 1.15)
                p.insert_text((x, y), value, fontsize=fs, fontname="helv")
                rep.slots_filled.append({"slot": f"{li.hit.norm} [{li.party or '-'}]", "field": rule.field,
                                         "page": page.index + 1, "flat": True})
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    doc.close()
    return rep


def _page_tokens(p: pymupdf.Page):
    """(text, rect) for every token-looking string on a PDF page."""
    out = []
    text = p.get_text("text")
    seen = set()
    for m in TOKEN_RX.finditer(text):
        s = m.group(0)
        if s in seen:
            continue
        seen.add(s)
        for r in p.search_for(s):
            out.append((s, r))
    return out


def _token_box(p: pymupdf.Page, rect: pymupdf.Rect) -> pymupdf.Rect:
    """The black redaction box drawn around a token (if any), else the token rect itself."""
    c = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
    best = None
    for d in p.get_drawings():
        fill = d.get("fill")
        r = d.get("rect")
        if not fill or r is None or max(fill) > 0.2 or not r.contains(c):
            continue
        if r.width > p.rect.width * 0.8 or r.height > rect.height * 4:
            continue
        if best is None or r.get_area() < best.get_area():
            best = r
    box = pymupdf.Rect(best) if best is not None else pymupdf.Rect(rect)
    box.include_rect(rect)
    return box + (-0.4, -0.4, 0.4, 0.4)


def _write_value(p: pymupdf.Page, box: pymupdf.Rect, rect: pymupdf.Rect, value: str) -> None:
    fs = max(5.0, min(11.0, box.height * 0.72))
    w = pymupdf.get_text_length(value, fontname="helv", fontsize=fs)
    room = max(box.width, p.rect.x1 - box.x0 - 4)
    if w > room:
        fs = max(4.0, fs * room / w)
    baseline = box.y1 - (box.height - fs) / 2 - fs * 0.18
    p.insert_text((box.x0 + 0.8, baseline), value, fontsize=fs, fontname="helv", color=(0, 0, 0))


# --------------------------------------------------------------------------- images
def _dark_box(arr: np.ndarray, bbox) -> tuple:
    """Extent of the dark redaction box surrounding an OCR'd token (else the token bbox)."""
    import cv2
    x0, y0, x1, y1 = (int(v) for v in bbox)
    h = max(4, y1 - y0)
    H, W = arr.shape[:2]
    wx0, wy0, wx1, wy1 = max(0, x0 - 2 * h), max(0, y0 - h), min(W, x1 + 2 * h), min(H, y1 + h)
    win = arr[wy0:wy1, wx0:wx1].mean(axis=2) < 70
    if win.size == 0 or win.mean() < 0.05:
        return (x0, y0, x1, y1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(win.astype(np.uint8), connectivity=8)
    best, area = None, 0
    for i in range(1, n):
        bx, by, bw, bh, a = stats[i]
        if bx <= x0 - wx0 + 2 and bx + bw >= x1 - wx0 - 2 and a > area:
            best, area = (bx, by, bw, bh), a
    if best is None:
        return (x0, y0, x1, y1)
    bx, by, bw, bh = best
    return (wx0 + bx, wy0 + by, wx0 + bx + bw, wy0 + by + bh)


def fill_image(src: Path, dst: Path, R: Resolver) -> FileReport:
    from .ocr import ocr_image
    from .render import _font
    rep = FileReport(file=str(src), output=str(dst))
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im)
    names = {re.sub(r"[^A-Z0-9]", "", k): k for k in R.tokens}
    draw = ImageDraw.Draw(im)
    for line in ocr_image(arr):
        for w in line:
            raw = w.text
            if "[" not in raw and "_" not in raw:
                continue
            key = re.sub(r"[^A-Z0-9]", "", raw.upper())
            best, score = None, 0
            for k, orig in names.items():
                sc = fuzz.ratio(key, k)
                if sc > score:
                    best, score = orig, sc
            if best is None or score < 88:
                if re.search(r"\[\[", raw):
                    rep.unresolved.append(raw)
                continue
            val = R.token(best)
            if not val:
                rep.unresolved.append(best)
                continue
            x0, y0, x1, y1 = _dark_box(arr, w.bbox)
            h = y1 - y0
            draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), fill=(255, 255, 255))
            size = max(8, int(h * 0.8))
            f = _font(size)
            while draw.textlength(val, font=f) > (x1 - x0) * 1.8 and size > 8:
                size -= 1
                f = _font(size)
            draw.text((x0, y0 + (h - size) / 2), val, fill=(0, 0, 0), font=f)
            rep.tokens_replaced += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)
    return rep


# --------------------------------------------------------------------------- office / text
def fill_textfile(src: Path, dst: Path, R: Resolver) -> FileReport:
    rep = FileReport(file=str(src), output=str(dst))
    txt = src.read_text(encoding="utf-8", errors="replace")
    ext = src.suffix.lower()
    safety.check_text(txt, ext)
    new, n, unres = R.replace_text(txt, markup=ext in (".html", ".htm", ".xml", ".md", ".markdown"))
    if ext in (".html", ".htm"):
        new = safety.lock_html(new)
    rep.tokens_replaced, rep.unresolved = n, unres
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new, encoding="utf-8")
    return rep


def fill_docx(src: Path, dst: Path, R: Resolver) -> FileReport:
    import docx
    rep = FileReport(file=str(src), output=str(dst))
    safety.check_docx(src)
    d = docx.Document(src)

    def paragraphs():
        for p in d.paragraphs:
            yield p
        for t in d.tables:
            for row in t.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        yield p
        for s in d.sections:
            for part in (s.header, s.footer):
                for p in part.paragraphs:
                    yield p

    for p in paragraphs():
        full = "".join(r.text for r in p.runs)
        new, n, unres = R.replace_text(full)
        rep.unresolved += unres
        if n and p.runs:
            p.runs[0].text = new
            for r in p.runs[1:]:
                r.text = ""
            rep.tokens_replaced += n
    dst.parent.mkdir(parents=True, exist_ok=True)
    d.save(dst)
    return rep


def fill_xlsx(src: Path, dst: Path, R: Resolver) -> FileReport:
    import openpyxl
    rep = FileReport(file=str(src), output=str(dst))
    safety.check_xlsx(src)
    wb = openpyxl.load_workbook(src, keep_links=False)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str):
                    if c.data_type == "f":      # never into a formula
                        rep.unresolved += [f"{m.group(0)} (in a formula, left out for your safety)" for m in TOKEN_RX.finditer(c.value)
                                           if any(R.token(g) for g in m.groups() if g)]
                        continue
                    new, n, unres = R.replace_text(c.value)
                    rep.unresolved += unres
                    if n:
                        c.value = new
                        c.data_type = "s"       # also if the value begins with "="
                        rep.tokens_replaced += n
    dst.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dst)
    return rep


# --------------------------------------------------------------------------- folder
def load_resolver(vault_location: Path, passphrase: Optional[str] = None) -> Resolver:
    vault = load_vault(vault_location, passphrase)
    profile = vault.profile
    if not profile:  # vaults written by older versions
        prof_path = find_vault(vault_location).parent / "profile.json"
        profile = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}
    return Resolver(vault, profile)


def fill_folder(input_dir: str | Path, vault_location: str | Path, out_dir: str | Path,
                passphrase: Optional[str] = None, settings: Optional[Settings] = None,
                progress: Callable[[str], None] = print) -> list[FileReport]:
    settings = settings or Settings()
    R = load_resolver(Path(vault_location), passphrase)
    root = Path(input_dir)
    out = Path(out_dir)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    base = root.parent if root.is_file() else root
    reports = []
    for f in files:
        rel = f.relative_to(base)
        dst = out / rel
        ext = f.suffix.lower()
        progress(f"filling {rel}")
        try:
            if ext == ".pdf":
                rep = fill_pdf(f, dst, R, settings)
            elif ext in IMAGE_EXT:
                rep = fill_image(f, dst.with_suffix(".png") if ext in (".heic", ".heif") else dst, R)
            elif ext in TEXT_EXT:
                rep = fill_textfile(f, dst, R)
            elif ext == ".docx":
                rep = fill_docx(f, dst, R)
            elif ext in (".xlsx", ".xlsm"):
                rep = fill_xlsx(f, dst.with_suffix(".xlsx"), R)     # macros are not kept
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                rep = FileReport(file=str(f), output=str(dst))
        except safety.UnsafeFile as e:
            rep = FileReport(file=str(f), error=str(e))
        except Exception as e:
            log.exception("fill failed")
            rep = FileReport(file=str(f), error=f"{type(e).__name__}: {e}")
        rep.unresolved = sorted(set(rep.unresolved))
        reports.append(rep)
    out.mkdir(parents=True, exist_ok=True)      # nothing was filled: it does not exist yet
    (out / "fill_report.json").write_text(json.dumps([r.__dict__ for r in reports], indent=1), encoding="utf-8")
    return reports

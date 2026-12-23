"""Post-redaction leak check: re-read every output (text layer AND fresh OCR of the
rendered pixels) and look for any original identifier value."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pymupdf
from PIL import Image
from rapidfuzz import fuzz

from .boilerplate import load as load_bp
from .config import FIELD_GROUP, Settings
from .layout import _split_by_gaps, group_lines
from .models import Word, bbox_area, bbox_intersection
from .ocr import LineCache, read_strips
from .patterns import scan
from .propagate import COMMON_WORDS
from .resolve import Vault
from .textutil import digits, norm_key


@dataclass
class Leak:
    file: str
    page: int
    token: str
    field: str
    found: str
    source: str     # "text" | "ocr" | "metadata"
    bbox: tuple | None = None


class LeakChecker:
    def __init__(self, vault: Vault, settings: Settings):
        self.settings = settings
        self.bp = load_bp()
        # OCR of an output file, keyed by its content: re-checking an unchanged file (e.g. a preview
        # copy kept for the final pass) costs no second OCR run. Share it between checkers.
        self.ocr_cache: dict = {}
        # Lines already read by a leak check. A rewritten copy usually differs only in its labels, so
        # only those are read again. Never shared with ingest: the check must not reuse its readings.
        self.line_cache = LineCache()
        # Called before each page with (page index, number of pages). May wait, or raise to leave the
        # file. False = do not read this page with OCR (slow); it is then listed in ``not_read``.
        self.before_page: Callable[[int, int], bool] = lambda page, pages: True
        self.not_read: list[bool] = []      # one entry per page not read: True if it is a picture of text
        self.nums, self.texts = [], []
        for t, info in vault.tokens.items():
            fld = info.get("field") or ""
            if not settings.redacts(fld) or fld == "signature":
                continue
            for v in set([info.get("value") or ""] + list(info.get("variants", []))):
                v = v.strip()
                if not v:
                    continue
                grp = FIELD_GROUP.get(fld, fld)
                d = digits(v)
                if grp in ("num", "id", "zip", "dob") and len(d) >= 5 and not re.search(r"[Xx*]", v):
                    if fld == "zip" or len(d) < 6:
                        continue  # 5-digit numbers are too ambiguous to search blindly
                    self.nums.append((t, fld, d))
                elif grp in ("name", "addr", "email"):
                    n = norm_key(v)
                    words = n.split()
                    if not words:
                        continue
                    if len(words) == 1 and (len(n) < 4 or n.lower() in COMMON_WORDS or self.bp.is_vocab(n)):
                        continue
                    if fld in ("city", "apt") and len(words) == 1 and len(n) < 5:
                        continue
                    self.texts.append((t, fld, n))

    def check_text(self, text: str, fuzzy: bool, fuzzy_names: bool = True) -> list[tuple[str, str, str]]:
        """Return (token, field, found) for identifier values present in text."""
        found = []
        if not text:
            return found
        from .patterns import COMB_PIPE
        text = COMB_PIPE.sub(" ", text)
        for m in re.finditer(r"\d(?:[ \-.]?\d){5,}", text):
            d = digits(m.group())
            for t, fld, v in self.nums:
                if v == d or (len(v) >= 9 and v in d) or (fuzzy and len(v) >= 9 and len(d) == len(v) and sum(a != b for a, b in zip(d, v)) <= 1):
                    found.append((t, fld, m.group()))
        n = " " + norm_key(text) + " "
        for t, fld, v in self.texts:
            if f" {v} " in n:
                found.append((t, fld, v))
            elif fuzzy and fuzzy_names and len(v) >= 10 and fuzz.partial_ratio(v, n) >= 93:
                # locate approximately for reporting
                found.append((t, fld, v + " (fuzzy)"))
        return found + self._unknown(text, found)

    def _unknown(self, text: str, known: list) -> list[tuple[str, str, str]]:
        """Unmistakable identifiers that detection never saw, so they are not in the vault."""
        seen = {digits(s) for _, _, s in known} - {""}
        out = []
        for line in re.sub(r"\[\[[A-Z0-9_ ]+\]\]", " | ", text).splitlines():
            for fld, s, e, conf in scan(line):
                v = line[s:e].strip()
                if fld not in ("ssn", "email", "phone", "card") or conf < 0.9 or not self.settings.redacts(fld):
                    continue
                if v in self.settings.never_redact or (digits(v) and digits(v) in seen):
                    continue
                if fld == "phone" and self.bp.contains(line):
                    continue   # printed on the blank form
                out.append((f"REDACTED_{fld.upper()}", fld, v))
        return out

    def check_name(self, name: str) -> bool:
        """True if a file or folder name contains personal data."""
        return any(self.check_text(n, False) for n in (name, re.sub(r"[\W_]+", " ", name)))

    # ------------------------------------------------------------------ files
    def check_pdf(self, path: Path, label: str) -> list[Leak]:
        leaks = []
        key = hashlib.sha1(Path(path).read_bytes()).hexdigest()
        with pymupdf.open(path) as doc:     # closed even if the run is stopped here
            meta = " ".join(str(v) for v in (doc.metadata or {}).values() if v)
            for t, fld, s in self.check_text(meta, False):
                leaks.append(Leak(label, -1, t, fld, s, "metadata"))
            for i, p in enumerate(doc):
                read = self.before_page(i, doc.page_count)
                txt = p.get_text("text")
                for w in p.widgets() or []:
                    txt += "\n" + str(w.field_value or "")
                for t, fld, s in self.check_text(txt, False):
                    leaks.append(Leak(label, i, t, fld, s, "text"))
                # a picture of text can only be checked by reading it, whatever the speed setting
                picture = sum(bbox_area(tuple(x["bbox"])) for x in p.get_image_info()) > 0.2 * p.rect.width * p.rect.height
                if not (self.settings.verify_ocr or picture):
                    continue
                if not read:
                    self.not_read.append(picture)
                    continue
                pix = p.get_pixmap(dpi=self.settings.ocr_dpi, alpha=False)
                from .ingest import pixmap_to_array
                img, scale = pixmap_to_array(pix), pix.w / p.rect.width
                lines = None if picture else self._digital_lines(p, img, scale, (key, i))
                if lines is None:
                    leaks += self._ocr_check(img, label, i, scale, (key, i))
                else:
                    leaks += self._check_lines(lines, label, i, 1.0, digital=True)
        return leaks

    def check_image(self, path: Path, label: str) -> list[Leak]:
        if not self.before_page(0, 1):
            self.not_read.append(True)
            return []
        key = (hashlib.sha1(Path(path).read_bytes()).hexdigest(), 0)
        img = np.asarray(Image.open(path).convert("RGB"))
        return self._ocr_check(img, label, 0, 1.0, key)

    def check_textfile(self, path: Path, label: str) -> list[Leak]:
        txt = path.read_text(encoding="utf-8", errors="replace")
        return [Leak(label, -1, t, fld, s, "text") for t, fld, s in self.check_text(txt, False)]

    # ------------------------------------------------------------------ digital pages
    def _digital_lines(self, p: pymupdf.Page, img: np.ndarray, scale: float, key: tuple) -> list[list[Word]] | None:
        """What can be read on a digital page, as OCR of the whole page would give it, but much faster:
        real text is taken from the file, and OCR reads only what is not real text - pictures, text drawn
        as shapes, and text in fonts whose letters do not look like what the file says they are.
        None = too much of that: read the whole page."""
        if key in self.ocr_cache:
            return self.ocr_cache[key]
        proven = self._proven_text(p, img, scale)
        areas = []
        for ink in _ink(img):
            for x0, y0, x1, y1 in proven:
                ink[max(0, int(y0)):int(y1) + 2, max(0, int(x0)):int(x1) + 2] = 0
            areas += _text_like(ink)
        for info in p.get_image_info():
            x0, y0, x1, y1 = (v * scale for v in info["bbox"])
            if min(x1 - x0, y1 - y0) >= 12:
                areas.append((int(x0), int(y0), int(x1) + 1, int(y1) + 1))
        areas = _merge(areas, img.shape)
        lines = _split_wide(group_lines([Word(text=w[4], bbox=tuple(w[:4])) for w in p.get_text("words") if w[4].strip()]))
        if areas:
            sheet, places = _sheet(img, areas)
            if sheet.shape[0] * sheet.shape[1] > 0.7 * img.shape[0] * img.shape[1]:
                return None
            real = [w for line in lines for w in line]
            for line in self._read_sheet(sheet, places, scale):
                # words of the file at the edge of an area: already there, in their full line
                line = [w for w in line if not any(
                    bbox_intersection(w.bbox, r.bbox) > 0.5 * bbox_area(w.bbox) and _letters(w.text) in _letters(r.text) for r in real)]
                if line:
                    lines.append(line)
        self.ocr_cache[key] = lines
        return lines

    def _proven_text(self, p: pymupdf.Page, img: np.ndarray, scale: float) -> list[tuple]:
        """Boxes (pixels) of the characters that visibly are what the file says. Tested by reading a
        few lines of every font on the page and comparing them with the file."""
        fonts: dict[str, list] = {}         # font -> [(text, box, character boxes)] of its runs
        for span in p.get_texttrace():
            if span["type"] == 3 or span.get("opacity", 1) < 0.1:
                continue                    # invisible: does not explain any ink
            run, last = [], None
            runs = fonts.setdefault(span["font"], [])
            for c in span["chars"]:
                if last and (abs(c[3][1] - last[3][1]) > 1 or not -span["size"] < c[3][0] - last[3][2] < 1.5 * span["size"]):
                    runs.append(run)
                    run = []
                run.append(c)
                last = c
            if run:
                runs.append(run)
        strips, tests = [], []
        for font, runs in fonts.items():
            # the longest line, and the one with most digits
            texts = [("".join(chr(c[0]) for c in r), r) for r in runs]
            free = [t for t in texts if "[[" not in t[0]] or texts
            for text, run in {id(t[1]): t for t in (max(free, key=lambda t: len(_letters(t[0]))),
                                                   max(free, key=lambda t: sum(ch.isdigit() for ch in t[0])))}.values():
                run = run[:90]
                want = _letters("".join(chr(c[0]) for c in run))
                x0, y0 = min(c[3][0] for c in run) * scale - 3, min(c[3][1] for c in run) * scale - 1
                x1, y1 = max(c[3][2] for c in run) * scale + 3, max(c[3][3] for c in run) * scale + 1
                strip = img[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                if len(want) >= 3 and min(strip.shape[:2]) >= 4:
                    strips.append(np.ascontiguousarray(strip))
                    tests.append((font, want))
        proven: dict[str, bool] = {}
        for (font, want), got in zip(tests, read_strips(strips, self.line_cache)):
            proven[font] = proven.get(font, True) and fuzz.ratio(want, _letters(got)) >= 70
        return [tuple(v * scale for v in c[3]) for font, runs in fonts.items() if proven.get(font) for r in runs for c in r]

    def _read_sheet(self, sheet: np.ndarray, places: list, scale: float) -> list[list[Word]]:
        """OCR of a _sheet, with positions on the page. Logos and frames recur, so sheets are remembered."""
        from .ocr import ocr_image
        key = ("sheet", sheet.shape, hashlib.sha256(sheet.tobytes()).digest())
        if key not in self.ocr_cache:
            self.ocr_cache[key] = ocr_image(sheet, self.line_cache)
        out = []
        for line in self.ocr_cache[key]:
            mid = (line[0].bbox[1] + line[0].bbox[3]) / 2
            top, x, y = max((pl for pl in places if pl[0] <= mid), default=places[0])
            out.append([Word(text=w.text, conf=w.conf, size=w.size / scale, origin="ocr", bbox=(
                (w.bbox[0] - SHEET_PAD + x) / scale, (w.bbox[1] - top + y) / scale,
                (w.bbox[2] - SHEET_PAD + x) / scale, (w.bbox[3] - top + y) / scale)) for w in line])
        return out

    def _ocr_check(self, img: np.ndarray, label: str, page: int, scale: float, key=None) -> list[Leak]:
        from .ocr import ocr_image
        lines = self.ocr_cache.get(key) if key else None
        if lines is None:
            lines = ocr_image(img, self.line_cache)
            if key:
                self.ocr_cache[key] = lines
        return self._check_lines(lines, label, page, scale)

    def _check_lines(self, lines: list[list[Word]], label: str, page: int, scale: float, digital: bool = False) -> list[Leak]:
        leaks = []
        comb_targets = [(t, fld, v) for t, fld, v in self.nums if len(v) == 9 and fld in ("ssn", "ein", "routing")]
        for line in lines:
            # comb boxes read in pieces ('7 9', '8', '9', '4 9 3 3'): most of a known number, in order
            if comb_targets:
                pieces = [w for w in line if re.fullmatch(r"[\d|]{1,4}", w.text.replace(" ", ""))]
                digs = "".join(re.sub(r"\D", "", w.text) for w in pieces)
                if 6 <= len(digs) <= 9:
                    for t, fld, v in comb_targets:
                        it = iter(v)
                        if all(c in it for c in digs):
                            bb = (min(w.bbox[0] for w in pieces) / scale, min(w.bbox[1] for w in pieces) / scale,
                                  max(w.bbox[2] for w in pieces) / scale, max(w.bbox[3] for w in pieces) / scale)
                            leaks.append(Leak(label, page, t, fld, digs + " (partial)", "ocr", bb))
                            break
            txt = " ".join(w.text for w in line)
            if "[[" in txt or "]]" in txt:
                # strip our own tokens before matching
                txt = re.sub(r"\[\[[A-Z0-9_ ]+\]\]", " ", txt)
            # A box label ("e") or a printed word ("credit") alone on its line is part of many names.
            # On digital pages, where such lines are common, it takes more than that to resemble one.
            own = not digital or (len(_letters(txt)) >= 4 and not all(self.bp.is_vocab(w) for w in norm_key(txt).split()))
            for t, fld, s in self.check_text(txt, True, fuzzy_names=own):
                bb = (min(w.bbox[0] for w in line) / scale, min(w.bbox[1] for w in line) / scale,
                      max(w.bbox[2] for w in line) / scale, max(w.bbox[3] for w in line) / scale)
                leaks.append(Leak(label, page, t, fld, s, "ocr", bb))
        return leaks


# --------------------------------------------------------------------------- what is not text on a digital page
SHEET_PAD = 20      # white space around the pieces of a page put together for OCR


def _letters(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", norm_key(s))


def _ink(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Everything darker, and everything lighter, than its surroundings, without ruling lines."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 8)
    around = cv2.blur(gray, (31, 31))       # light letters: only on a dark ground, else the gaps in dark text count
    light = ((around < 150) & (gray > around.astype(np.int16) + 25)).astype(np.uint8) * 255
    for ink in (dark, light):
        for size in ((1, 70), (70, 1)):
            lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(size, np.uint8))
            ink &= ~cv2.dilate(lines, np.ones((3, 3), np.uint8))
    return dark, light


def _text_like(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Places where three or more marks of the size of letters stand in a row."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    marks = np.zeros_like(ink)
    boxes = [(x, y, x + w, y + h) for x, y, w, h, _ in stats[1:] if 8 <= h <= 160 and w >= 2]
    for x0, y0, x1, y1 in boxes:
        marks[y0:y1, max(0, x0 - 40):x1 + 40] = 255      # 5 mm: never cut a number at a dash or space
    n, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    count = np.zeros(n, int)
    for x0, y0, x1, y1 in boxes:
        count[labels[(y0 + y1) // 2, (x0 + x1) // 2]] += 1
    return [(x, y, x + w, y + h) for (x, y, w, h, _), c in zip(stats[1:], count[1:]) if c >= 3 or w - 80 > 3 * h]


def _merge(areas: list[tuple], shape: tuple) -> list[tuple]:
    """Join areas that touch, with a little margin, so that no line of text is cut."""
    if not areas:
        return []
    m = np.zeros(shape[:2], np.uint8)
    for x0, y0, x1, y1 in areas:
        m[max(0, y0 - 8):y1 + 8, max(0, x0 - 30):x1 + 30] = 255
    while True:
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:]]
        for x0, y0, x1, y1 in boxes:
            m[y0:y1, x0:x1] = 255
        if cv2.connectedComponents(m, connectivity=8)[0] == n:
            return sorted(boxes, key=lambda b: (b[1], b[0]))


def _sheet(img: np.ndarray, areas: list[tuple]) -> tuple[np.ndarray, list[tuple]]:
    """The areas below each other on white, and for each (top on the sheet, x and y on the page).
    At least 736 pixels wide and high: OCR would enlarge anything smaller, which is slow."""
    width = max(736, max(a[2] - a[0] for a in areas) + 2 * SHEET_PAD)
    height = max(736, sum(a[3] - a[1] + SHEET_PAD for a in areas) + SHEET_PAD)
    sheet, places, top = np.full((height, width, 3), 255, np.uint8), [], SHEET_PAD
    for x0, y0, x1, y1 in areas:
        sheet[top:top + y1 - y0, SHEET_PAD:SHEET_PAD + x1 - x0] = img[y0:y1, x0:x1]
        places.append((top, x0, y0))
        top += y1 - y0 + SHEET_PAD
    return sheet, places


def _split_wide(lines: list[list[Word]]) -> list[list[Word]]:
    """Columns next to each other are different lines, as they are for OCR."""
    return [g for line in lines for g in _split_by_gaps(line, 2.5)]

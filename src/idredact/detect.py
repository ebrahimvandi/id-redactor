"""Per-page PII detection.

Detectors (all return ``Finding`` objects):

* ``label``   - printed labels ("Employee's social security number") -> value in the same form cell
* ``field``   - fillable-PDF widgets whose printed label announces an identifier
* ``pattern`` - validated regexes (SSN/ITIN, EIN, phone, e-mail, card, routing ...)
* ``address`` - street / P.O. box / "City, ST 12345" lines and the name line above them
* ``ner``     - optional spaCy person names in prose
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dfield
from typing import Optional

import numpy as np

from . import layout
from .boilerplate import Boilerplate
from .forms import (ADDR, BLOCK, CITYLINE, DEPENDENT_HDR, NONE, ORG_PARTIES, ROWVAL, SIG, SINGLE, LabelHit,
                    find_labels, label_norm, party_from_label)
from .models import BBox, Finding, FormField, Page, Segment, bbox_union, h_overlap, v_overlap
from .patterns import COMB_PIPE, RX, scan, scan_address, validate
from .textutil import is_amount

ORG_WORDS = re.compile(r"\b(inc|llc|l\.l\.c|corp|corporation|company|co|bank|credit union|trust|fund|group|partners|llp|lp|"
                       r"pllc|associates|holdings|university|college|hospital|services|securities|financial|investments?|"
                       r"insurance|mortgage|brokerage|federal|national|association|n\.a|department|agency|foundation|"
                       r"church|school|district|ltd|pc|p\.c|clinic|capital|management|solutions|systems|technologies|"
                       r"enterprises|industries|labs?|consulting|advisors|realty|properties|logistics|healthcare)\b\.?", re.I)


@dataclass
class LabelInfo:
    seg: Segment
    hit: LabelHit
    bbox: BBox                   # bbox of the label text (incl. continuation lines)
    party: Optional[str] = None
    cont: list = dfield(default_factory=list)   # continuation segments


class PageDetector:
    def __init__(self, page: Page, bp: Boilerplate, settings=None):
        self.page = page
        self.bp = bp
        self.settings = settings
        self.findings: list[Finding] = []
        self.labels: list[LabelInfo] = []
        self.label_spans: dict[int, list[tuple[int, int]]] = {}   # seg idx -> label char spans
        self.lh = page.median_text_height
        self.skew = self._estimate_skew()

    def _estimate_skew(self) -> float:
        """Text-line slope dy/dx (photos / tilted scans), from long OCR'd lines."""
        slopes = []
        for sg in self.page.segments:
            if len(sg.words) < 4 or sg.bbox[2] - sg.bbox[0] < 0.2 * self.page.width:
                continue
            a, b = sg.words[0], sg.words[-1]
            dx = (b.bbox[0] + b.bbox[2]) / 2 - (a.bbox[0] + a.bbox[2]) / 2
            if dx > 0:
                slopes.append(((b.bbox[1] + b.bbox[3]) / 2 - (a.bbox[1] + a.bbox[3]) / 2) / dx)
        if len(slopes) < 3:
            return 0.0
        slopes.sort()
        return slopes[len(slopes) // 2]

    def _same_row(self, ref: BBox, other: BBox, thresh: float = 0.5) -> bool:
        """Row test that follows the page's text slope (far-right cells drift in skewed photos)."""
        shift = self.skew * (((other[0] + other[2]) / 2) - ((ref[0] + ref[2]) / 2))
        return layout.same_row(ref, (other[0], other[1] - shift, other[2], other[3] - shift), thresh)

    # ================================================================== utilities
    def _add(self, field: str, value: str, boxes, detector: str, conf: float, party=None,
             segs=(), widget=None) -> None:
        value = value.strip()
        if not value or not boxes:
            return
        self.findings.append(Finding(field=field, value=value, page=self.page.index, boxes=list(boxes),
                                     detector=detector, confidence=conf, party=party, widget=widget,
                                     segs=tuple(segs)))

    def _add_span(self, seg: Segment, s: int, e: int, field: str, detector: str, conf: float, party=None):
        # trim whitespace / separators at the edges of the span
        txt = seg.text
        while s < e and txt[s] in " ,;:|":
            s += 1
        while e > s and txt[e - 1] in " ,;:|":
            e -= 1
        if e <= s:
            return
        self._add(field, txt[s:e], seg.span_boxes(s, e), detector, conf, party, segs=((seg.idx, s, e),))

    def _free_spans(self, seg: Segment) -> list[tuple[int, int]]:
        """Char spans of ``seg`` not covered by label text."""
        spans = sorted(self.label_spans.get(seg.idx, []))
        out, pos = [], 0
        for a, b in spans:
            if a > pos:
                out.append((pos, a))
            pos = max(pos, b)
        if pos < len(seg.text):
            out.append((pos, len(seg.text)))
        res = []
        for a, b in out:
            chunk = seg.text[a:b]
            if chunk.strip(" :#-.,()"):
                # strip trailing/leading punctuation-only pieces
                la = len(chunk) - len(chunk.lstrip(" :#-.,"))
                lb = len(chunk.rstrip(" :#-,"))
                if lb > la:
                    res.append((a + la, a + lb))
        return res

    def _is_pure_label(self, seg: Segment) -> bool:
        return seg.idx in self.label_spans and not self._free_spans(seg)

    # ================================================================== run
    def run(self) -> list[Finding]:
        page = self.page
        for sg in page.segments:
            sg.boilerplate = self.bp.contains(sg.text)
        self._find_labels()
        self._label_values()
        self._field_values()
        self._patterns()
        self._addresses()
        if self.settings is None or getattr(self.settings, "use_ner", True):
            self._ner()
        return self.findings

    # ================================================================== labels
    def _find_labels(self) -> None:
        segs = self.page.segments
        for sg in segs:
            hits = find_labels(sg.text)
            if not hits:
                continue
            for h in hits:
                boxes = sg.span_boxes(h.start, h.end)
                info = LabelInfo(seg=sg, hit=h, bbox=bbox_union(boxes) if boxes else sg.bbox)
                self.labels.append(info)
                self.label_spans.setdefault(sg.idx, []).append((h.start, h.end))
        # continuation lines of multi-line labels (e.g. 1099 "PAYER'S name, street address, ... / or foreign postal code")
        for info in self.labels:
            tail = info.seg.text[info.hit.end:].strip()
            runs_on = bool(tail) or bool(re.search(r"(,|\(|\b(and|or|the|of|a|an|to|your|enter))\s*$", info.seg.text.strip(), re.I))
            if info.hit.rule.layout not in (BLOCK, ADDR, CITYLINE) and not runs_on:
                continue   # a complete one-line label ("Spouse's social security number") does not continue
            last = info.seg
            for _ in range(3):
                nxt = self._seg_directly_below(last)
                if nxt is None or nxt.idx in self.label_spans:
                    break
                starts_lower = bool(re.match(r"^[a-z(]", nxt.text.strip()))
                if not re.search(r"[A-Za-z]{2}", nxt.text):
                    break   # a lone number under a label is a value, never more label text
                if nxt.boilerplate or (starts_lower and abs(nxt.height - last.height) <= 0.3 * last.height
                                       and not any(c.isdigit() for c in nxt.text[:3])):
                    info.cont.append(nxt)
                    self.label_spans.setdefault(nxt.idx, []).append((0, len(nxt.text)))
                    info.bbox = bbox_union([info.bbox, nxt.bbox])
                    last = nxt
                else:
                    break
        for info in self.labels:
            info.seg.is_label = True
            info.party = self._explicit_party(info)
        for _ in range(3):  # inherit from neighbouring labels (row first, then column), chains allowed
            for info in self.labels:
                if info.party is None:
                    info.party = self._neighbour_party(info)
        if any(li.party == "taxpayer" for li in self.labels):
            for info in self.labels:
                if info.party is None and info.hit.rule.field in ("phone", "email", "dob", "id", "occupation"):
                    info.party = "taxpayer"

    def _seg_directly_below(self, seg: Segment) -> Optional[Segment]:
        best, best_gap = None, None
        for sg in self.page.segments:
            if sg.bbox[1] < seg.bbox[3] - 0.3 * seg.height:
                continue
            gap = sg.bbox[1] - seg.bbox[3]
            if gap > 0.7 * seg.height:
                continue
            if not (seg.bbox[0] - 1.2 * seg.height <= sg.bbox[0] <= seg.bbox[0] + 3.0 * seg.height):
                continue
            if best is None or gap < best_gap:
                best, best_gap = sg, gap
        return best

    def _explicit_party(self, info: LabelInfo) -> Optional[str]:
        return info.hit.rule.party or party_from_label(info.hit.norm) or self._dependent_header(info.bbox)

    def _neighbour_party(self, info: LabelInfo) -> Optional[str]:
        best, best_dx = None, None
        for other in self.labels:
            if other is info or not other.party or not layout.same_row(other.bbox, info.bbox, 0.5):
                continue
            if other.bbox[2] > info.bbox[0] + 1:
                continue
            dx = info.bbox[0] - other.bbox[2]
            if best_dx is None or dx < best_dx:
                best, best_dx = other.party, dx
        if best:
            return best
        cands = [o for o in self.labels if o is not info and o.party and o.bbox[3] <= info.bbox[1] + 1
                 and info.bbox[1] - o.bbox[3] < 4 * self.lh and o.bbox[0] < info.bbox[2] and o.bbox[2] > info.bbox[0]]
        if cands:
            return max(cands, key=lambda o: o.bbox[3]).party
        return None

    def _resolve_party(self, info: LabelInfo, value_bbox: Optional[BBox] = None) -> Optional[str]:
        rule = info.hit.rule
        if rule.party:
            return rule.party
        p = party_from_label(info.hit.norm)
        if p:
            return p
        dep = self._dependent_header(value_bbox or info.bbox)
        if dep:
            return dep
        return info.party if info.party else self._neighbour_party(info)

    def _dependent_header(self, bbox: BBox) -> Optional[str]:
        """'Dependent N' column header for a value: the header above it whose centre is nearest
        (headers are centred over columns; values may be left-aligned or split into comb cells)."""
        if not hasattr(self, "_dep_headers"):
            self._dep_headers = []
            for sg in self.page.segments:
                m = DEPENDENT_HDR.search(label_norm(sg.text))
                if m:
                    self._dep_headers.append(((sg.bbox[0] + sg.bbox[2]) / 2, sg.bbox, m.group(1)))
        if not self._dep_headers:
            return None
        vx = (bbox[0] + bbox[2]) / 2
        cands = [(abs(vx - cx), n, hb) for cx, hb, n in self._dep_headers
                 if hb[3] <= bbox[1] + 1 and bbox[1] - hb[3] <= 12 * self.lh]
        if not cands:
            return None
        cands.sort()
        dist, n, hb = cands[0]
        # must lie within that header's column (half the spacing to the neighbouring header)
        xs = sorted(cx for cx, hb2, _ in self._dep_headers if abs(hb2[1] - hb[1]) < 2 * self.lh)
        if len(xs) > 1:
            spacing = min(b - a for a, b in zip(xs, xs[1:]))
            if dist > 0.6 * spacing:
                return None
        elif dist > 12 * self.lh:
            return None
        return f"dependent_{n}"

    # ------------------------------------------------------------------ value regions
    def _next_label_right(self, info: LabelInfo) -> Optional[float]:
        xs = [o.bbox[0] for o in self.labels if o is not info and layout.same_row(o.bbox, info.bbox, 0.4)
              and o.bbox[0] > info.bbox[2]]
        return min(xs) if xs else None

    def _below_region(self, info: LabelInfo, max_lines: int) -> tuple[BBox, bool, dict]:
        page, lb = self.page, info.bbox
        lh = max(1.0, info.seg.height)
        cell = layout.find_cell(page, lb, max_down=max(3.0, max_lines * 2.4))
        left = cell["left"] if cell["found_left"] else lb[0] - lh * 0.6
        nx = self._next_label_right(info)
        if cell["found_right"]:
            right = min(cell["right"], nx - lh * 0.3) if nx else cell["right"]
        else:
            right = nx - lh * 0.3 if nx else min(page.width, lb[0] + page.width * 0.5)
        bottom = cell["bottom"] if cell["found_bottom"] else lb[3] + lh * 2.2 * max_lines
        top = lb[3] - lh * 0.35
        return (left, top, right, bottom), cell["found_bottom"], cell

    def _above_region(self, info: LabelInfo, max_lines: int, cell: dict) -> BBox:
        lb, lh = info.bbox, max(1.0, info.seg.height)
        left = cell["left"] if cell.get("found_left") else lb[0] - lh * 0.6
        right = cell["right"] if cell.get("found_right") else min(self.page.width, lb[0] + self.page.width * 0.5)
        top = lb[1] - lh * 2.2 * max_lines
        # stop at the nearest label above that overlaps horizontally
        for o in self.labels:
            if o is info or o.bbox[3] > lb[1]:
                continue
            if h_overlap(o.bbox, (left, 0, right, 1)) > 0 and o.bbox[0] < right and o.bbox[2] > left:
                top = max(top, o.bbox[3])
        return (left, top, right, lb[1] + lh * 0.2)

    def _owner_above(self, sg: Segment) -> Optional[LabelInfo]:
        """The rule label printed closest above a value (same column), if any."""
        lh = max(1.0, sg.height)
        best, best_gap = None, None
        for o in self.labels:
            if o.hit.rule.field is None or o.seg is sg:
                continue
            gap = sg.bbox[1] - o.bbox[3]
            if -0.5 * lh <= gap < 1.6 * lh and o.bbox[0] - lh <= sg.bbox[0] <= o.bbox[2] + 0.5 * lh:
                if best is None or gap < best_gap:
                    best, best_gap = o, gap
        return best

    def _owner_left(self, sg: Segment) -> Optional[LabelInfo]:
        """A row label ('Account number', '(3) SSN') at the start of the value's own row."""
        best, best_dx = None, None
        for o in self.labels:
            # strict alignment here (no skew shift): a value must not be claimed by the row above
            if o.hit.rule.field is None or o.seg is sg or not layout.same_row(o.bbox, sg.bbox, 0.55):
                continue
            dx = sg.bbox[0] - o.bbox[2]
            # a row label sits right next to its value ('Routing number  0 4 9 ...'); long labels whose
            # skewed bounding boxes merely overlap a far-away value's row do not own it
            if 0 <= dx < 6 * max(self.lh, 1.0) and (best is None or dx < best_dx):
                best, best_dx = o, dx
        return best

    def _collect(self, region: BBox, stop_at_label: bool, numeric: bool = False,
                 own: frozenset = frozenset()) -> list[list[tuple[Segment, int, int]]]:
        """Free (non-label, non-boilerplate) text spans inside region grouped into rows.

        ``numeric``: the expected value is a number, so lone digits (comb boxes) count even
        though a lone digit is also printed form text (box numbers)."""
        segs = sorted(layout.segments_in(self.page, region, 0.6), key=lambda s: (s.bbox[1], s.bbox[0]))
        items = []
        for sg in segs:
            if sg.boilerplate and not (numeric and re.fullmatch(r"\d", sg.text.strip())):
                continue
            if own:
                for ob in (self._owner_above(sg), self._owner_left(sg)):
                    if ob is not None and ob.seg.idx not in own and not any(c.idx in own for c in ob.cont):
                        break   # belongs to another label printed right above it / at the start of its row
                else:
                    ob = None
                if ob is not None:
                    continue
            if self._is_pure_label(sg):
                if stop_at_label and sg.idx not in own:
                    break
                continue
            for a, b in self._free_spans(sg):
                if self.bp.contains(sg.text[a:b]) and not (numeric and re.fullmatch(r"\d", sg.text[a:b].strip())):
                    continue
                items.append((sg, a, b))
        rows: list[list[tuple[Segment, int, int]]] = []
        for it in items:
            if rows and layout.same_row(rows[-1][0][0].bbox, it[0].bbox, 0.5):
                rows[-1].append(it)
            else:
                rows.append([it])
        for r in rows:
            r.sort(key=lambda it: it[0].bbox[0])
        return rows

    def _row_right(self, info: LabelInfo, multi: bool, numeric: bool = False) -> list[tuple[Segment, int, int]]:
        """Values to the right of the label on the same row (checks each line of a multi-line label)."""
        for line in [info.seg] + info.cont:
            x_end = info.bbox[2] if line is info.seg and not info.cont else line.bbox[2]
            if line is info.seg:
                spans = self.label_spans.get(line.idx, [])
                x_end = max([b for b in [line.span_boxes(a, e)[-1][2] for a, e in spans if a == info.hit.start and line.span_boxes(a, e)]] or [x_end])
            out = self._row_right_of(line, x_end, multi, numeric)
            if out:
                return out
        return []

    def _owned_by_other_label(self, sg: Segment, line: Segment) -> bool:
        lh = max(1.0, sg.height)
        for o in self.labels:
            if o.seg is line or line in o.cont or o.hit.rule.field is None:
                continue
            if o.bbox[3] <= sg.bbox[1] + 0.3 * lh and sg.bbox[1] - o.bbox[3] < 1.6 * lh \
                    and o.bbox[0] - lh <= sg.bbox[0] <= o.bbox[2] + 0.5 * lh:
                return True
        return False

    def _row_right_of(self, line: Segment, x_end: float, multi: bool,
                      numeric: bool = False) -> list[tuple[Segment, int, int]]:
        out = []
        cands = [sg for sg in self.page.segments if sg is not line and self._same_row(line.bbox, sg.bbox, 0.5)
                 and sg.bbox[0] >= x_end - 1]
        cands.sort(key=lambda s: s.bbox[0])
        max_gap = (self.page.width * 0.9) if multi else max(self.lh * 22, self.page.width * 0.12)
        prev_x = x_end
        digitish = re.compile(r"[\dOoIlSB](?:\s?[\dOoIlSB]){0,3}|[\d()\-./ ]{3,12}")
        for sg in cands:
            if out and not multi:
                # keep gathering a number typed into comb boxes ('3' '6' '6' '2' ...), nothing else
                if not (numeric and digitish.fullmatch(sg.text.strip()) and sg.bbox[0] - prev_x < 3 * self.lh):
                    break
            elif sg.bbox[0] - prev_x > max_gap:
                break
            lone_digit = numeric and re.fullmatch(r"\d", sg.text.strip())
            if not out and self._owned_by_other_label(sg, line):
                # the value has its own label right above it (e.g. "WI" under "State"): not ours
                if not multi:
                    break
                prev_x = sg.bbox[2]
                continue
            if (self._is_pure_label(sg) or sg.boilerplate) and not lone_digit:
                if not multi:
                    break
                prev_x = sg.bbox[2]
                continue
            for a, b in self._free_spans(sg):
                if lone_digit or not self.bp.contains(sg.text[a:b]):
                    out.append((sg, a, b))
            prev_x = sg.bbox[2]
        return out

    def _label_values(self) -> None:
        for info in self.labels:
            rule = info.hit.rule
            if rule.layout == NONE or rule.field is None:
                continue
            if rule.layout == SIG:
                self._signature(info)
                continue
            # try value positions in order; stop at the first that yields a valid value
            for name, rows in self._candidate_rows(info):
                if rows and self._emit_rows(info, rows, name):
                    break

    def _candidate_rows(self, info: LabelInfo):
        rule, seg, h = info.hit.rule, info.seg, info.hit
        # (a) same segment, right after the label ("SSN: 123-45-6789"); never inside printed form text
        if not seg.boilerplate:
            rest = [(a, b) for a, b in self._free_spans(seg) if a >= h.end]
            if rest:
                nxt = min([a for a, b in self.label_spans.get(seg.idx, []) if a > h.end] or [len(seg.text)])
                a, b = rest[0][0], min(rest[0][1], nxt)
                if b > a:
                    self._cur_xr = None
                    yield "same", [[(seg, a, b)]]
        # (b) to the right on the same row (row labels, dependents grid)
        numeric = rule.field in ("ssn", "ein", "routing", "account", "id", "phone", "zip")
        if numeric and rule.layout == SINGLE:
            rr0 = self._row_right(info, multi=False, numeric=True)
            if rr0 and validate(rule.expect or rule.field, COMB_PIPE.sub(" ", " ".join(sg.text[a:b] for sg, a, b in rr0))):
                # a complete number right next to the label ('Routing number  0 4 9 2 5 8 9 9 4') wins
                nx = self._next_label_right(info)
                self._cur_xr = (info.bbox[2], nx if nx else self.page.width)
                yield "right", [rr0]
        ml0 = rule.max_lines if rule.layout in (BLOCK, ADDR, CITYLINE) else 1
        region0, fb0, cell0 = self._below_region(info, ml0)
        lh0 = max(1.0, seg.height)
        if fb0 and (cell0["bottom"] - info.bbox[3]) >= 0.9 * lh0:
            own0 = frozenset([seg.idx] + [c.idx for c in info.cont])
            rows0 = self._collect(region0, stop_at_label=False, numeric=numeric, own=own0)
            if rows0:
                # the label tops a ruled cell that holds a value: that value, not the neighbouring cell
                self._cur_xr = (region0[0], region0[2])
                yield "below", rows0[:ml0]
        if rule.layout in (SINGLE, ROWVAL):
            rr = self._row_right(info, multi=(rule.layout == ROWVAL), numeric=numeric)
            groups = None
            if rule.layout == ROWVAL and rr:
                # several values across a row only in a grid with column headers (1040 dependents);
                # pieces in the same column (OCR'd comb digits) form one value
                cols: dict = {}
                for it in rr:
                    hdr = self._dependent_header(it[0].bbox)
                    if hdr:
                        cols.setdefault(hdr, []).append(it)
                groups = list(cols.values())
                if not groups:
                    rr = self._row_right(info, multi=False, numeric=numeric)
                    groups = [rr] if rr else []
            if rr:
                nx = self._next_label_right(info)
                self._cur_xr = (info.bbox[2], nx if nx else self.page.width)
                yield "right", (groups if rule.layout == ROWVAL else [rr])
        # (c) below the label inside its form cell (or above it when the label sits at the cell bottom)
        ml = rule.max_lines if rule.layout in (BLOCK, ADDR, CITYLINE) else 1
        region, found_bottom, cell = self._below_region(info, ml)
        lh = max(1.0, seg.height)
        label_at_bottom = found_bottom and (cell["bottom"] - info.bbox[3]) < 0.9 * lh
        numeric = rule.field in ("ssn", "ein", "routing", "account", "id", "phone", "zip")
        # direct evidence first: a value inside the label's own cell (skewed photos inflate label
        # heights, so the "label sits on the cell's bottom line" test alone is unreliable)
        own = frozenset([seg.idx] + [c.idx for c in info.cont])
        rows = self._collect(region, stop_at_label=not found_bottom, numeric=numeric, own=own)
        if rows and not (label_at_bottom and (cell["bottom"] - info.bbox[3]) < 0.35 * lh):
            self._cur_xr = (region[0], region[2])
            yield "below", rows[:ml]
        elif label_at_bottom:
            # label printed on a rule line: the value may be in the box underneath (W-9 TIN boxes) -
            # unless that box starts with its own label (then the label belongs to the cell above it)
            y_line = cell["bottom"]
            probe = (info.bbox[0], y_line + 1, info.bbox[2], y_line + 1 + lh)
            c2 = layout.find_cell(self.page, probe, max_down=max(3.0, ml * 2.4))
            bottom2 = c2["bottom"] if c2["found_bottom"] else y_line + lh * 2.4 * ml
            region2 = (region[0], y_line, region[2], bottom2)
            segs = sorted(layout.segments_in(self.page, region2, 0.6), key=lambda s: (s.bbox[1], s.bbox[0]))
            segs = [sg for sg in segs if not (sg.boilerplate and not re.fullmatch(r"\d", sg.text.strip()))
                    or self._is_pure_label(sg)]
            first = segs[0] if segs else None
            if first is not None and not self._is_pure_label(first):
                rows = self._collect(region2, stop_at_label=True, numeric=numeric)
                if rows:
                    self._cur_xr = (region2[0], region2[2])
                    yield "below", rows[:ml]
        if rule.layout in (BLOCK, ADDR) and label_at_bottom:
            ar = self._above_region(info, ml, cell)
            rows = self._collect(ar, stop_at_label=False)
            if rows:
                self._cur_xr = (ar[0], ar[2])
                yield "above", rows[-ml:]

    def _emit_rows(self, info: LabelInfo, rows, how: str) -> bool:
        n0 = len(self.findings)
        rule = info.hit.rule
        if rule.layout in (BLOCK, ADDR):
            self._emit_block(info, rows)
        elif rule.layout == CITYLINE:
            for row in rows:
                for sg, a, b in row:
                    self._emit_cityline(sg, a, b, info.party, rule.conf)
        elif rule.layout == ROWVAL:
            multi_rows = how == "below" and len(rows) > 1
            for i, row in enumerate(rows):
                bb = bbox_union([it[0].bbox for it in row])
                if how == "right":   # keep comb redactions inside this value's own column
                    c = layout.find_cell(self.page, bb, max_down=1.0)
                    self._cur_xr = (c["left"] if c["found_left"] else bb[0] - 2 * self.lh,
                                    c["right"] if c["found_right"] else bb[2] + 2 * self.lh)
                party = self._resolve_party(info, bb)
                if multi_rows and party in (None, "taxpayer", "spouse") and self._near_word("dependent", info.bbox):
                    party = f"dependent_{i + 1}"
                self._emit_items(rule.field, row, party, rule.conf, rule.expect)
        else:
            for row in rows:
                self._emit_items(rule.field, row, info.party, rule.conf, rule.expect)
        return len(self.findings) > n0

    FRAG_MIN = {"ssn": 5, "ein": 5, "routing": 5, "account": 4, "id": 1}
    FRAG_MAX = {"ssn": 9, "ein": 9, "routing": 9, "account": 24, "id": 14}

    def _emit_fragments(self, field: str, items, party, conf: float) -> bool:
        """Number boxes read by OCR in pieces ('1 2', '4', '6', '5 1') with some digits missed entirely:
        redact the whole value span of the cell so unread digits are covered too."""
        if field not in self.FRAG_MIN:
            return False
        text = COMB_PIPE.sub(" ", " ".join(sg.text[a:b] for sg, a, b in items))
        if not all(re.fullmatch(r"[\dOoIlSB]{1,4}", t) for t in text.split()):
            return False          # only pure digit pieces (comb boxes), never alphanumeric IDs
        letters = sum(c.isalpha() for c in text)
        nd = len(re.sub(r"\D", "", text.translate(str.maketrans("OoIlSB", "001158"))))
        if nd < self.FRAG_MIN[field] or nd > self.FRAG_MAX[field] + 2 or letters > 2:
            return False
        if field in ("ssn", "ein", "routing") and nd != 9:
            conf = min(conf, 0.65)   # redact the area, but never trust this value for re-filling
        boxes, segs = [], []
        for sg, a, b in items:
            boxes += sg.span_boxes(a, b)
            segs.append((sg.idx, a, b))
        rb = bbox_union(boxes)
        cap = max(rb[2] - rb[0], 4 * self.lh)
        xr = getattr(self, "_cur_xr", None) or (rb[0] - cap, rb[2] + cap)
        x0 = max(min(xr[0], rb[0]), rb[0] - cap)
        x1 = min(max(xr[1], rb[2]), rb[2] + cap)
        # never extend over real words on the same row (only over blank space / unread digits)
        mine = {id(sg.words[i]) for sg, a, b in items for i in sg.span_words(a, b)}
        for w in self.page.words:
            if id(w) in mine or v_overlap(w.bbox, rb) < 0.4 or re.fullmatch(r"[\dOoIlSB\-\u2013]{1,2}", w.text):
                continue
            if w.bbox[0] >= rb[2] - 0.5:
                x1 = min(x1, w.bbox[0] - 0.3 * self.lh)
            elif w.bbox[2] <= rb[0] + 0.5:
                x0 = max(x0, w.bbox[2] + 0.3 * self.lh)
        joined = re.sub(r"\s+", "", text)
        self._add(field, joined, [(x0, rb[1], x1, rb[3])], "label", conf if conf < 0.7 else conf * 0.95,
                  party, segs=segs)
        return True

    def _emit_items(self, field: str, items, party, conf: float, expect=None) -> None:
        """Emit one value that may be split across several segments (comb boxes: '1 2 3 4 5 6 7 8 9')."""
        toks = COMB_PIPE.sub(" ", " ".join(sg.text[a:b] for sg, a, b in items)).split()
        if field in self.FRAG_MIN and len(toks) >= 2 and all(re.fullmatch(r"[\dOoIlSB]{1,4}", t) for t in toks):
            # digits read in pieces: cover the whole span (OCR may have missed some digits entirely)
            if self._emit_fragments(field, items, party, conf):
                return
        if len(items) == 1:
            sg, a, b = items[0]
            v = sg.text[a:b].strip(" :#,;")
            if field in self.FRAG_MIN and not validate(expect or field, v) and self._emit_fragments(field, items, party, conf):
                return
            self._emit_value(field, sg, a, b, party, conf, expect)
            return
        joined = " ".join(sg.text[a:b].strip() for sg, a, b in items)
        if validate(expect or field, joined) and field not in ("state", "country", "occupation"):
            boxes, segs = [], []
            for sg, a, b in items:
                boxes += sg.span_boxes(a, b)
                segs.append((sg.idx, a, b))
            self._add(field, joined, boxes, "label", conf, party, segs=segs)
            return
        if self._emit_fragments(field, items, party, conf):
            return
        for sg, a, b in items:
            self._emit_value(field, sg, a, b, party, conf, expect)

    def _near_word(self, word: str, bbox: BBox) -> bool:
        for sg in self.page.segments:
            if word in sg.text.lower() and abs(sg.bbox[1] - bbox[1]) < 12 * self.lh and sg.bbox[0] < bbox[2]:
                return True
        return False

    def _emit_value(self, field: str, sg: Segment, a: int, b: int, party, conf: float, expect=None) -> None:
        v = sg.text[a:b].strip(" :#,;")
        if field in ("state", "country", "occupation"):
            if validate(field, v):
                self._add_span(sg, a, b, field, "label", conf, party)
            return
        if not validate(expect or field, v):
            # a "City, ST ZIP" value under a city label, or a full name under a first-name label
            if field in ("city", "address", "street") and RX["cityline"].search(v):
                self._emit_cityline(sg, a, b, party, conf)
            return
        if field == "address":
            if RX["cityline"].search(v):
                self._emit_cityline(sg, a, b, party, conf)
                return
            if RX["street"].search(v) or RX["pobox"].search(v):
                field = "street"
        if field == "name" and party in ORG_PARTIES:
            field = "org_name"
        if field == "ssn" and party in ORG_PARTIES and re.fullmatch(r"\d{2}-\d{7}", v.strip()):
            field = "ein"
        if field == "ein" and re.fullmatch(r"\d{3}-\d{2}-\d{4}", v.strip()):
            field = "ssn"   # sole proprietor payer using an SSN
        self._add_span(sg, a, b, field, "label", conf, party)

    def _emit_cityline(self, sg: Segment, a: int, b: int, party, conf: float) -> None:
        sub = sg.text[a:b]
        m = RX["cityline"].search(sub)
        if m:
            for grp, fld in (("city", "city"), ("state", "state"), ("zip", "zip")):
                self._add_span(sg, a + m.start(grp), a + m.end(grp), fld, "label", conf, party)
            # anything before the city on the same span (street on one line)
            pre = sub[:m.start("city")].strip(" ,")
            if pre and validate("address", pre):
                self._add_span(sg, a, a + m.start("city"), "street" if RX["street"].search(pre) else "address",
                               "label", conf, party)
            post = sub[m.end("zip"):].strip(" ,")
            if post and validate("country", post):
                self._add_span(sg, a + m.end("zip"), b, "country", "label", conf, party)
            return
        # foreign / partial: try "City ST" or "City" + zip
        mz = re.search(r"\b\d{5}(?:-\d{4})?\b", sub)
        if mz:
            self._add_span(sg, a + mz.start(), a + mz.end(), "zip", "label", conf, party)
            pre = sub[:mz.start()].strip(" ,")
            if pre:
                self._add_span(sg, a, a + mz.start(), "city", "label", conf * 0.9, party)
        elif validate("address", sub):
            self._add_span(sg, a, b, "address", "label", conf * 0.9, party)

    def _claimed(self, sg: Segment, a: int, b: int) -> bool:
        for f in self.findings:
            if f.detector not in ("label", "field"):
                continue
            for c, s, e in f.segs:
                if c == sg.idx and max(s, a) < min(e, b):
                    return True
        return False

    def _emit_block(self, info: LabelInfo, rows) -> None:
        rule = info.hit.rule
        party = info.party
        has_name = rule.layout == BLOCK
        rows = [[it for it in row if not self._claimed(*it)] for row in rows]
        rows = [r for r in rows if r]
        for i, row in enumerate(rows):
            text = " ".join(sg.text[a:b] for sg, a, b in row)
            for sg, a, b in row:
                v = sg.text[a:b]
                if is_amount(v.strip()):
                    continue
                if RX["phone"].search(v) and len(re.sub(r"\D", "", v)) >= 10:
                    m = RX["phone"].search(v)
                    self._add_span(sg, a + m.start(), a + m.end(), "phone", "label", rule.conf, party)
                    rest = (v[:m.start()] + v[m.end():]).strip(" ,")
                    if not rest:
                        continue
                if RX["cityline"].search(v) or (i > 0 and re.search(r"\b\d{5}(-\d{4})?\s*$", v)):
                    self._emit_cityline(sg, a, b, party, rule.conf)
                elif i == 0 and has_name and not RX["street"].search(v) and not RX["pobox"].search(v):
                    fld = "org_name" if (party in ORG_PARTIES or ORG_WORDS.search(v)) else "name"
                    if validate(fld if fld == "org_name" else "name", v) or fld == "org_name":
                        self._add_span(sg, a, b, fld, "label", rule.conf, party)
                    else:
                        self._add_span(sg, a, b, "address", "label", rule.conf * 0.9, party)
                elif RX["street"].search(v) or RX["pobox"].search(v):
                    self._add_span(sg, a, b, "street", "label", rule.conf, party)
                elif RX["unit"].fullmatch(v.strip()):
                    self._add_span(sg, a, b, "apt", "label", rule.conf, party)
                elif i == 1 and has_name and ORG_WORDS.search(v) is None and validate("name", v) and \
                        not RX["street"].search(text):
                    # second name line (e.g. "JANE R SMITH" under "JOHN Q SMITH", or "c/o ...")
                    self._add_span(sg, a, b, "name", "label", rule.conf * 0.9, party)
                elif validate("address", v):
                    self._add_span(sg, a, b, "address", "label", rule.conf * 0.9, party)

    def _signature(self, info: LabelInfo) -> None:
        """Typed signatures ("/s/ John Smith") or handwriting ink in the signature cell."""
        page = self.page
        region, found_bottom, cell = self._below_region(info, 2)
        lb = info.bbox
        # signature often sits to the right of the label on the same line too
        right_region = (lb[2], lb[1] - 0.5 * self.lh, region[2], lb[3] + 0.5 * self.lh)
        for reg in (region, right_region):
            for row in self._collect(reg, stop_at_label=not found_bottom):
                for sg, a, b in row:
                    v = sg.text[a:b]
                    if validate("name", v.replace("/s/", "").strip()) or v.strip().startswith("/s/"):
                        self._add_span(sg, a, b, "signature", "label", 0.85, info.party)
        if page.image is None or page.kind == "pdf_text":
            return
        # handwriting: dark pixels in the region that are not OCR'd words or ruling lines
        s = page.img_scale
        x0, y0, x1, y1 = (max(0, int(region[0] * s)), max(0, int(lb[3] * s)),
                          min(page.image.shape[1], int(region[2] * s)), min(page.image.shape[0], int(region[3] * s)))
        if x1 - x0 < 10 or y1 - y0 < 5:
            return
        crop = page.image[y0:y1, x0:x1].mean(axis=2) < 110
        if page.hmask is not None:
            crop &= ~page.hmask[y0:y1, x0:x1]
            crop &= ~page.vmask[y0:y1, x0:x1]
        for w in layout.words_in(page, (region[0], lb[3], region[2], region[3])):
            wx0, wy0, wx1, wy1 = (int(w.bbox[0] * s) - x0, int(w.bbox[1] * s) - y0, int(w.bbox[2] * s) - x0, int(w.bbox[3] * s) - y0)
            crop[max(0, wy0):max(0, wy1), max(0, wx0):max(0, wx1)] = False
        if crop.mean() > 0.004:
            ys, xs = np.nonzero(crop)
            box = ((xs.min() + x0) / s - 2, (ys.min() + y0) / s - 2, (xs.max() + x0) / s + 2, (ys.max() + y0) / s + 2)
            self._add("signature", "<signature>", [box], "label", 0.8, info.party)

    # ================================================================== fillable form fields
    def _field_label(self, f: FormField) -> Optional[LabelInfo]:
        """Find the printed label that describes a widget (above / left / below)."""
        fx0, fy0, fx1, fy1 = f.rect
        fw = fx1 - fx0
        best, best_score = None, 1e9
        others = [o for o in self.page.fields if o is not f]

        def blocked_vertically(ya: float, yb: float) -> bool:
            for o in others:
                if o.rect[1] >= ya - 0.5 and o.rect[3] <= yb + 0.5 and h_overlap(o.rect, f.rect) > 0.3:
                    return True
            return False

        # candidate "labels": rule hits AND any other printed segment (non-rule labels block rule labels)
        cands: list[tuple[BBox, Optional[LabelInfo]]] = [(li.bbox, li) for li in self.labels]
        def inside_widget(b: BBox) -> bool:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            return any(o.rect[0] - 1 <= cx <= o.rect[2] + 1 and o.rect[1] - 1 <= cy <= o.rect[3] + 1
                       for o in self.page.fields)

        for sg in self.page.segments:
            # field values show up in the page text of fillable PDFs - they are values, not labels
            if sg.idx not in self.label_spans and not DEPENDENT_HDR.search(label_norm(sg.text)) \
                    and not inside_widget(sg.bbox):
                cands.append((sg.bbox, None))
        for bb, li in cands:
            lh = max(1.0, bb[3] - bb[1])
            # above
            gap = fy0 - bb[3]
            if -0.6 * lh <= gap <= 2.5 * lh and fx0 - 8 <= bb[0] <= fx0 + max(0.55 * fw, 10):
                if not blocked_vertically(bb[3], fy0):
                    score = max(0.0, gap) + 0.05 * abs(bb[0] - fx0)
                    if score < best_score:
                        best, best_score = li, score
            # left, same row
            if v_overlap(bb, f.rect) >= 0.4 and bb[2] <= fx0 + 2:
                gap = fx0 - bb[2]
                between = [sg for sg in self.page.segments if v_overlap(sg.bbox, f.rect) >= 0.4
                           and sg.bbox[0] >= bb[2] - 0.5 and sg.bbox[2] <= fx0 + 0.5 and sg.bbox != bb
                           and not any(o.rect[0] - 1 <= sg.bbox[0] and sg.bbox[2] <= o.rect[2] + 1 for o in others)]
                if not between and gap <= self.page.width * 0.5:
                    score = 2.0 + gap * 0.25
                    if score < best_score:
                        best, best_score = li, score
            # below - only address blocks (W-2 box f prints its label under the value)
            gap = bb[1] - fy1
            below_ok = li is None or li.hit.rule.layout in (BLOCK, ADDR)
            if below_ok and -0.5 * lh <= gap <= 1.2 * lh and fx0 - 8 <= bb[0] <= fx0 + max(0.4 * fw, 10):
                if not blocked_vertically(fy1, bb[1]):
                    score = 6.0 + max(0.0, gap)
                    if score < best_score:
                        best, best_score = li, score
        return best

    def _field_values(self) -> None:
        for f in self.page.fields:
            if f.kind not in ("text", "combobox") or not f.value.strip():
                continue
            li = self._field_label(f)
            if li is not None:
                f.label = li.seg.text
                f.label_bbox = li.bbox
            if li is None or li.hit.rule.layout == NONE or li.hit.rule.field is None:
                continue
            rule = li.hit.rule
            party = self._resolve_party(li, f.rect)
            if rule.layout == ROWVAL:
                dep = self._dependent_header(f.rect)
                party = dep or party
            if rule.field in ("ssn", "ein") and re.fullmatch(r"\d{2,7}", f.value.strip()):
                self._split_tin(f, rule, party)
                continue
            self._emit_widget(f, rule, party)

    def _split_tin(self, f: FormField, rule, party) -> None:
        """TIN typed into separate boxes (W-9: 3 + 2 + 4 digits). Group same-row digit fields."""
        parts = [f]
        for o in sorted(self.page.fields, key=lambda o: o.rect[0]):
            if o is f or o.rect[0] <= parts[-1].rect[0] or o.rect[0] - parts[-1].rect[2] > 40:
                continue
            if v_overlap(o.rect, f.rect) < 0.5 or not re.fullmatch(r"\d{1,7}", o.value.strip()):
                continue
            parts.append(o)
        joined = "".join(p.value.strip() for p in parts)
        if len(joined) != 9:
            return
        fld = rule.field
        full = f"{joined[:3]}-{joined[3:5]}-{joined[5:]}" if len(parts) == 3 else f"{joined[:2]}-{joined[2:]}"
        if len(parts) == 2 and fld == "ssn":
            fld = "ein"
        for p in parts:
            v = p.value
            s = len(v) - len(v.lstrip())
            self.findings.append(Finding(field=fld, value=full, page=self.page.index, boxes=[p.rect],
                                         detector="field", confidence=rule.conf, party=party, widget=p.name,
                                         segs=(("w", s, s + len(v.strip())),)))

    def _emit_widget(self, f: FormField, rule, party) -> None:
        box = [f.rect]
        val = f.value
        lines = [(m.start(), m.end()) for m in re.finditer(r"[^\r\n]+", val)]

        def add(fld, s, e, conf=rule.conf):
            v = val[s:e].strip()
            if not v:
                return
            s2 = s + (len(val[s:e]) - len(val[s:e].lstrip()))
            self.findings.append(Finding(field=fld, value=v, page=self.page.index, boxes=box, detector="field",
                                         confidence=conf, party=party, widget=f.name, segs=(("w", s2, s2 + len(v)),)))

        def cityline(s, e):
            sub = val[s:e]
            m = RX["cityline"].search(sub)
            if m:
                for grp in ("city", "state", "zip"):
                    add(grp, s + m.start(grp), s + m.end(grp))
                pre = sub[:m.start("city")].strip(" ,")
                if pre:
                    add("street" if RX["street"].search(pre) else "address", s, s + m.start("city"))
            else:
                add("address", s, e, rule.conf * 0.9)

        if rule.layout in (BLOCK, ADDR):
            for i, (s, e) in enumerate(lines):
                v = val[s:e]
                if RX["phone"].search(v) and len(re.sub(r"\D", "", v)) >= 10:
                    m = RX["phone"].search(v)
                    add("phone", s + m.start(), s + m.end())
                    continue
                if RX["cityline"].search(v):
                    cityline(s, e)
                elif i == 0 and rule.layout == BLOCK and not RX["street"].search(v):
                    add("org_name" if (party in ORG_PARTIES or ORG_WORDS.search(v)) else "name", s, e)
                elif RX["street"].search(v) or RX["pobox"].search(v):
                    add("street", s, e)
                else:
                    add("address", s, e, rule.conf * 0.9)
            return
        if rule.layout == CITYLINE or (rule.field in ("city",) and RX["cityline"].search(val)):
            for s, e in lines or [(0, len(val))]:
                cityline(s, e)
            return
        fld = rule.field
        if fld in ("first_name", "last_name", "name") and party in ORG_PARTIES:
            fld = "org_name"
        if fld == "ein" and re.fullmatch(r"\d{3}-?\d{2}-?\d{4}", val.strip()) and not re.fullmatch(r"\d{2}-\d{7}", val.strip()):
            fld = "ssn" if "-" in val else fld
        if fld == "ssn" and party in ORG_PARTIES and re.fullmatch(r"\d{2}-\d{7}", val.strip()):
            fld = "ein"
        if fld == "signature":
            add("signature", 0, len(val))
            return
        if fld in ("state", "country", "occupation") or validate(rule.expect or fld, val.strip()) or \
                fld in ("first_name", "last_name", "name", "org_name", "street", "address", "city", "apt"):
            # labelled widget: trust the label even when the value is unusual (e.g. foreign postal code)
            add(fld, 0, len(val))

    # ================================================================== patterns
    def _patterns(self) -> None:
        for sg in self.page.segments:
            for fld, s, e, conf in scan(sg.text):
                if sg.boilerplate and fld not in ("ssn", "email"):
                    continue
                self._add_span(sg, s, e, fld, "pattern", conf)
        # identifiers OCR split into two neighbouring segments: "(799)" + "438-6517"
        segs = sorted(self.page.segments, key=lambda s: (round(s.bbox[1] / max(1.0, s.height)), s.bbox[0]))
        for a in segs:
            if a.boilerplate and not re.search(r"\d", a.text):
                continue
            for b in segs:
                if b is a or not layout.same_row(a.bbox, b.bbox, 0.5):
                    continue
                gap = b.bbox[0] - a.bbox[2]
                if not (0 <= gap < 1.2 * max(a.height, b.height)):
                    continue
                joined = a.text + " " + b.text
                cut = len(a.text)
                for fld, s0, e0, conf in scan(joined):
                    if s0 < cut < e0 and fld in ("ssn", "ein", "phone", "card", "routing", "account", "email"):
                        segs_ = [(a.idx, s0, cut), (b.idx, 0, e0 - cut - 1)]
                        boxes = a.span_boxes(s0, cut) + b.span_boxes(0, e0 - cut - 1)
                        self._add(fld, joined[s0:e0], boxes, "pattern", conf * 0.95, segs=segs_)
        for f in self.page.fields:
            if f.kind not in ("text", "combobox") or not f.value.strip():
                continue
            for fld, s, e, conf in scan(f.value):
                self.findings.append(Finding(field=fld, value=f.value[s:e], page=self.page.index, boxes=[f.rect],
                                             detector="pattern", confidence=conf, widget=f.name, segs=(("w", s, e),)))

    # ================================================================== address blocks
    def _addresses(self) -> None:
        from .config import IRS_CITY_ZIPS
        page = self.page
        n_block = 0
        last_party, last_bbox = None, None
        for sg in sorted(page.segments, key=lambda s: (s.bbox[1], s.bbox[0])):
            if sg.boilerplate:
                continue
            hits = scan_address(sg.text)
            if not hits:
                continue
            street_hit = any(h[0] == "street" for h in hits)
            city_hit = [h for h in hits if h[0] == "city"]
            if city_hit:
                cs, ce = city_hit[0][1], city_hit[0][2]
                z = [h for h in hits if h[0] == "zip"]
                if z and (sg.text[cs:ce].strip().lower(), sg.text[z[0][1]:z[0][2]][:5]) in IRS_CITY_ZIPS:
                    continue
                # city regex is greedy on the left: drop leading words that are labels / street parts
                city_txt = sg.text[cs:ce]
                if street_hit:
                    st = [h for h in hits if h[0] == "street"][0]
                    if st[2] > cs:
                        cs = max(cs, st[2])
                        while cs < ce and sg.text[cs] in " ,":
                            cs += 1
                hits = [h for h in hits if h[0] != "city"] + ([("city", cs, ce, 0.85)] if ce > cs else [])
            if last_bbox is not None and 0 <= sg.bbox[1] - last_bbox[3] < 1.2 * sg.height \
                    and abs(sg.bbox[0] - last_bbox[0]) < 3 * sg.height:
                party = last_party          # next line of the same mailing address
            else:
                n_block += 1
                party = f"block_{page.index}_{n_block}"
            last_party, last_bbox = party, sg.bbox
            for fld, s, e, conf in hits:
                self._add_span(sg, s, e, fld, "address", conf, party)
            if street_hit or city_hit:
                self._name_above_address(sg, party)

    def _name_above_address(self, sg: Segment, party: str) -> None:
        """Mailing-address blocks: the 1-2 lines right above the street line are names."""
        cur = sg
        for depth in range(2):
            above = None
            for o in self.page.segments:
                if o.bbox[3] > cur.bbox[1] + 0.3 * cur.height or cur.bbox[1] - o.bbox[3] > 0.9 * cur.height:
                    continue
                if abs(o.bbox[0] - cur.bbox[0]) > 1.5 * cur.height:
                    continue
                above = o
            if above is None or above.boilerplate or above.idx in self.label_spans:
                return
            v = above.text.strip()
            if scan_address(v):
                cur = above
                continue
            if ORG_WORDS.search(v) and validate("org_name", v):
                self._add_span(above, 0, len(above.text), "org_name", "address", 0.8, party)
            elif validate("name", v) and sum(1 for t in v.split() if t[:1].isupper()) >= max(2, len(v.split()) - 1):
                self._add_span(above, 0, len(above.text), "name", "address", 0.8, party)
            else:
                return
            cur = above

    # ================================================================== NER (optional)
    def _ner(self) -> None:
        from . import ner
        if not ner.available():
            return
        for sg in self.page.segments:
            if sg.boilerplate or len(sg.text.split()) < 4 or sg.idx in self.label_spans:
                continue
            for s, e in ner.persons(sg.text):
                v = sg.text[s:e]
                toks = v.split()
                if len(toks) < 2 or not all(t[:1].isupper() for t in toks):
                    continue
                if all(self.bp.is_vocab(t) for t in toks):
                    continue
                self._add_span(sg, s, e, "name", "ner", 0.7)


def detect_page(page: Page, bp: Boilerplate, settings=None) -> list[Finding]:
    return PageDetector(page, bp, settings).run()

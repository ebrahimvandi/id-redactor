"""Core data structures shared by every stage of the pipeline.

Coordinates are always in *page units*: PDF points for PDF pages, pixels for
image files.  ``Page.img_scale`` converts page units -> rendered-image pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1


# --------------------------------------------------------------------------- geometry
def bbox_union(boxes) -> BBox:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def bbox_area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def bbox_intersection(a: BBox, b: BBox) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def bbox_pad(b: BBox, px: float, py: Optional[float] = None) -> BBox:
    py = px if py is None else py
    return (b[0] - px, b[1] - py, b[2] + px, b[3] + py)


def v_overlap(a: BBox, b: BBox) -> float:
    """Vertical overlap as a fraction of the smaller height."""
    inter = min(a[3], b[3]) - max(a[1], b[1])
    h = min(a[3] - a[1], b[3] - b[1])
    return max(0.0, inter) / h if h > 0 else 0.0


def h_overlap(a: BBox, b: BBox) -> float:
    inter = min(a[2], b[2]) - max(a[0], b[0])
    w = min(a[2] - a[0], b[2] - b[0])
    return max(0.0, inter) / w if w > 0 else 0.0


def point_in(b: BBox, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


# --------------------------------------------------------------------------- text units
@dataclass
class Word:
    text: str
    bbox: BBox
    conf: float = 1.0
    size: float = 0.0          # font size (PDF) or glyph height (OCR)
    origin: str = "text"       # "text" (PDF text layer) | "ocr"
    seg: int = -1              # index of the Segment this word belongs to
    block: int = -1            # PDF text block (keeps different PDF objects apart)

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def sub_bbox(self, start: int, end: int) -> BBox:
        """Approximate bbox of characters [start, end) by proportional width."""
        n = max(1, len(self.text))
        start, end = max(0, start), min(n, end)
        if start == 0 and end == n:
            return self.bbox
        x0, y0, x1, y1 = self.bbox
        w = (x1 - x0) / n
        return (x0 + w * start, y0, x0 + w * end, y1)


@dataclass
class Segment:
    """A horizontal run of words on one visual line with no large gaps."""
    words: list[Word]
    text: str = ""
    offsets: list[tuple[int, int]] = field(default_factory=list)  # char span of each word
    bbox: BBox = (0, 0, 0, 0)
    idx: int = -1
    boilerplate: bool = False   # matches printed blank-form text
    is_label: bool = False      # matched a label rule

    @classmethod
    def build(cls, words: list[Word]) -> "Segment":
        words = sorted(words, key=lambda w: w.bbox[0])
        parts, offsets, pos = [], [], 0
        for w in words:
            if parts:
                pos += 1
            offsets.append((pos, pos + len(w.text)))
            parts.append(w.text)
            pos += len(w.text)
        return cls(words=words, text=" ".join(parts), offsets=offsets,
                   bbox=bbox_union(w.bbox for w in words))

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def span_boxes(self, start: int, end: int) -> list[BBox]:
        """Boxes covering characters [start, end) of ``self.text`` (one per word touched)."""
        out = []
        for w, (a, b) in zip(self.words, self.offsets):
            lo, hi = max(a, start), min(b, end)
            if lo < hi:
                out.append(w.sub_bbox(lo - a, hi - a))
        return out

    def span_words(self, start: int, end: int) -> list[int]:
        return [i for i, (a, b) in enumerate(self.offsets) if max(a, start) < min(b, end)]


@dataclass
class FormField:
    """An interactive (AcroForm) field on a fillable PDF."""
    name: str
    rect: BBox
    value: str
    kind: str                 # "text" | "checkbox" | "radio" | "combobox" | "listbox" | "other"
    maxlen: int = 0
    xref: int = 0
    label: str = ""           # printed label inferred from page text
    label_bbox: Optional[BBox] = None
    column_header: str = ""   # e.g. "Dependent 2"


@dataclass
class Page:
    doc_id: str
    index: int
    width: float
    height: float
    kind: str                         # "pdf_text" | "pdf_scan" | "image"
    words: list[Word] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    fields: list[FormField] = field(default_factory=list)
    image: Optional[np.ndarray] = None    # RGB render, uint8 HxWx3
    img_scale: float = 1.0                # pixels per page unit
    dpi: int = 0                          # resolution ``image`` was rendered at (PDF pages)
    rasterized: bool = False              # PDF page written as an image because editing it failed
    hmask: Optional[np.ndarray] = None    # horizontal ruling lines (at render scale)
    vmask: Optional[np.ndarray] = None    # vertical ruling lines
    ocr_used: bool = False
    rotation: int = 0                     # degrees applied to make text upright (images)

    @property
    def median_text_height(self) -> float:
        hs = sorted(w.height for w in self.words if w.height > 0)
        return hs[len(hs) // 2] if hs else (10.0 if self.kind != "image" else 20.0)


@dataclass
class Finding:
    field: str                 # semantic type, see config.FIELD_TYPES
    value: str                 # text exactly as it appears in the document
    page: int
    boxes: list[BBox]
    detector: str
    confidence: float = 0.9
    party: Optional[str] = None      # local party hint: taxpayer, spouse, dependent_1, employer, payer, block_3 ...
    widget: Optional[str] = None     # form field name if the value came from a widget
    key: Optional[tuple] = None      # entity key (field group, normalized value) assigned during resolution
    token: Optional[str] = None      # placeholder token assigned during resolution
    segs: tuple = ()                 # (segment index, start, end) spans, for text substitution
    ref: Optional[tuple] = None      # (doc_id, party) of the finding a propagated match came from

    def short(self) -> str:
        return f"{self.field}:{self.value!r} p{self.page} [{self.detector}] party={self.party} tok={self.token}"


@dataclass
class Document:
    path: str
    doc_id: str
    kind: str                       # "pdf" | "image"
    pages: list[Page] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    error: Optional[str] = None
    unread: list[int] = field(default_factory=list)     # scanned pages with something on them but no text OCR could read
    skipped: bool = False           # left out because the user said so
    out_name: str = ""              # output path without extension, free of personal data
    distinct: Optional[list] = None # findings without repeats, see pipeline._distinct
    preview: Optional[dict] = None  # early copy released before the final pass (name, signature, paths)

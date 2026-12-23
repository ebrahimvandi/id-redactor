"""Layout analysis: line segments, ruling-line masks, and form-cell lookup."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .models import BBox, Page, Segment, Word, bbox_union, v_overlap


# --------------------------------------------------------------------------- segments
def _split_by_gaps(words: list[Word], gap_factor: float, page: Optional[Page] = None) -> list[list[Word]]:
    words = sorted(words, key=lambda w: w.bbox[0])
    if not words:
        return []
    hs = sorted(w.height for w in words)
    h = hs[len(hs) // 2] or 1.0
    groups, cur = [], [words[0]]
    for w in words[1:]:
        gap = w.bbox[0] - cur[-1].bbox[2]
        prev = cur[-1]
        block_change = w.block >= 0 and prev.block >= 0 and w.block != prev.block
        ruled = page is not None and gap > 0.15 * h and v_line_between(
            page, prev.bbox[2], w.bbox[0], min(prev.bbox[1], w.bbox[1]), max(prev.bbox[3], w.bbox[3]))
        if gap > gap_factor * h or (block_change and gap > 0.35 * h) or ruled:
            groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    groups.append(cur)
    return groups


def group_lines(words: list[Word]) -> list[list[Word]]:
    """Cluster words into visual lines by vertical centre (robust to tall glyphs)."""
    if not words:
        return []
    hs = sorted(w.height for w in words if w.height > 0)
    med = hs[len(hs) // 2] if hs else 10.0
    lines: list[list[Word]] = []
    centers: list[float] = []
    heights: list[float] = []
    for w in sorted(words, key=lambda w: (w.bbox[1] + w.bbox[3]) / 2):
        cy = (w.bbox[1] + w.bbox[3]) / 2
        best, best_d = -1, None
        for i in range(len(lines) - 1, max(-1, len(lines) - 8), -1):
            tol = 0.4 * min(heights[i], max(w.height, 1.0))
            d = abs(centers[i] - cy)
            if d <= tol and (best_d is None or d < best_d) and w.height < 2.2 * heights[i] and heights[i] < 2.2 * max(w.height, 1):
                best, best_d = i, d
        if best >= 0:
            lines[best].append(w)
            n = len(lines[best])
            centers[best] = (centers[best] * (n - 1) + cy) / n
            heights[best] = sorted(x.height for x in lines[best])[n // 2]
        else:
            lines.append([w])
            centers.append(cy)
            heights.append(max(w.height, 1.0))
    return lines


def build_segments(page: Page, line_groups: Optional[list[list[Word]]] = None, gap_factor: float = 1.6) -> None:
    """Populate page.segments.  ``line_groups`` are pre-grouped lines (OCR text boxes)."""
    if line_groups is None:
        line_groups = group_lines(page.words)
    segs: list[Segment] = []
    for line in line_groups:
        for grp in _split_by_gaps(line, gap_factor, page):
            segs.append(Segment.build(grp))
    segs.sort(key=lambda s: (round(s.bbox[1] / max(1.0, s.height)), s.bbox[0]))
    page.words = []
    for i, s in enumerate(segs):
        s.idx = i
        for w in s.words:
            w.seg = i
            page.words.append(w)
    page.segments = segs


def same_row(a: BBox, b: BBox, thresh: float = 0.5) -> bool:
    return v_overlap(a, b) >= thresh


# --------------------------------------------------------------------------- ruling lines
def compute_line_masks(page: Page) -> None:
    """Detect horizontal / vertical ruling lines on the rendered page image."""
    if page.image is None:
        return
    gray = cv2.cvtColor(page.image, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    th = max(6, int(page.median_text_height * page.img_scale))
    hk = max(25, int(th * 4.0))
    vk = max(18, int(th * 2.2))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    # bridge 1-2 px breaks
    hmask = cv2.dilate(hmask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    vmask = cv2.dilate(vmask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    page.hmask = hmask > 0
    page.vmask = vmask > 0


def _scan_h_line(mask: np.ndarray, xs: np.ndarray, y_start: int, y_end: int, step: int) -> Optional[int]:
    """Scan rows from y_start toward y_end; return the first row where most xs hit a line."""
    h = mask.shape[0]
    need = max(1, int(len(xs) * 0.6))
    for y in range(y_start, y_end, step):
        if 0 <= y < h and int(mask[y, xs].sum()) >= need:
            return y
    return None


def _scan_v_line(mask: np.ndarray, ys: np.ndarray, x_start: int, x_end: int, step: int) -> Optional[int]:
    w = mask.shape[1]
    need = max(1, int(len(ys) * 0.6))
    for x in range(x_start, x_end, step):
        if 0 <= x < w and int(mask[ys, x].sum()) >= need:
            return x
    return None


def find_cell(page: Page, label: BBox, max_down: float = 7.0, max_up: float = 1.6) -> dict:
    """Ray-cast from a label to the surrounding ruling lines.

    Returns dict with keys top/bottom/left/right (page units) and flags found_*.
    Distances are limited in multiples of the label height.
    """
    s = page.img_scale
    lh = max(1.0, label[3] - label[1])
    res = {"top": label[1] - lh * 0.3, "bottom": None, "left": None, "right": None,
           "found_top": False, "found_bottom": False, "found_left": False, "found_right": False}
    if page.hmask is None:
        return res
    H, W = page.hmask.shape
    lx0, ly0, lx1, ly1 = (int(label[0] * s), int(label[1] * s), int(label[2] * s), int(label[3] * s))
    lx0, lx1 = max(0, lx0), min(W - 1, max(lx0 + 1, lx1))
    xs = np.linspace(lx0, lx1, num=min(12, max(2, lx1 - lx0)), dtype=int)
    y = _scan_h_line(page.hmask, xs, ly0, int(ly0 - lh * s * max_up), -1)
    if y is not None:
        res["top"], res["found_top"] = y / s, True
    y = _scan_h_line(page.hmask, xs, ly1 + 1, int(ly1 + lh * s * max_down), 1)
    if y is not None:
        res["bottom"], res["found_bottom"] = y / s, True
    # vertical boundaries are probed at the label's own row
    ys = np.linspace(max(0, ly0), min(H - 1, ly1), num=5, dtype=int)
    x = _scan_v_line(page.vmask, ys, lx0 - 1, max(0, int(lx0 - lh * s * 3)), -1)
    if x is not None:
        res["left"], res["found_left"] = x / s, True
    x = _scan_v_line(page.vmask, ys, lx1 + 1, W, 1)
    if x is not None:
        res["right"], res["found_right"] = x / s, True
    return res


def h_line_between(page: Page, x0: float, x1: float, y0: float, y1: float) -> bool:
    """True if a horizontal ruling line crosses the band [y0,y1] across [x0,x1]."""
    if page.hmask is None:
        return False
    s = page.img_scale
    H, W = page.hmask.shape
    xa, xb = max(0, int(x0 * s)), min(W - 1, int(x1 * s))
    if xb <= xa:
        return False
    xs = np.linspace(xa, xb, num=min(10, xb - xa + 1), dtype=int)
    ya, yb = max(0, int(y0 * s)), min(H - 1, int(y1 * s))
    return _scan_h_line(page.hmask, xs, ya, yb + 1, 1) is not None


def v_line_between(page: Page, x0: float, x1: float, y0: float, y1: float) -> bool:
    if page.vmask is None:
        return False
    s = page.img_scale
    H, W = page.vmask.shape
    ya, yb = max(0, int(y0 * s)), min(H - 1, int(y1 * s))
    if yb <= ya:
        return False
    ys = np.linspace(ya, yb, num=min(6, yb - ya + 1), dtype=int)
    xa, xb = max(0, int(x0 * s)), min(W - 1, int(x1 * s))
    return _scan_v_line(page.vmask, ys, xa, xb + 1, 1) is not None


def segments_in(page: Page, region: BBox, min_frac: float = 0.5) -> list[Segment]:
    out = []
    for sg in page.segments:
        b = sg.bbox
        ix = max(0.0, min(b[2], region[2]) - max(b[0], region[0]))
        iy = max(0.0, min(b[3], region[3]) - max(b[1], region[1]))
        area = (b[2] - b[0]) * (b[3] - b[1])
        if area > 0 and ix * iy / area >= min_frac:
            out.append(sg)
    return out


def words_in(page: Page, region: BBox) -> list[Word]:
    out = []
    for w in page.words:
        cx, cy = (w.bbox[0] + w.bbox[2]) / 2, (w.bbox[1] + w.bbox[3]) / 2
        if region[0] <= cx <= region[2] and region[1] <= cy <= region[3]:
            out.append(w)
    return out


def union(boxes) -> BBox:
    return bbox_union(boxes)

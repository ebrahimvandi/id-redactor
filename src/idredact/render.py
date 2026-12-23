"""Write redacted outputs (PDF / images) and LLM-friendly text exports."""
from __future__ import annotations

import io
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .config import Settings
from .models import BBox, Document, Finding, Page, bbox_pad, bbox_union, v_overlap

log = logging.getLogger(__name__)


def tok(t: str) -> str:
    return f"[[{t}]]"


# --------------------------------------------------------------------------- helpers
def active(f: Finding, settings: Settings) -> bool:
    return f.token is not None and settings.redacts(f.field)


def merge_line_boxes(boxes: list[BBox]) -> list[BBox]:
    """Merge boxes of one finding that sit on the same text line."""
    out: list[BBox] = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        if out and v_overlap(out[-1], b) > 0.5 and b[0] - out[-1][2] < 1.5 * (b[3] - b[1]):
            out[-1] = bbox_union([out[-1], b])
        else:
            out.append(b)
    return out


def substitute(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Replace [start,end) spans with replacement strings (non-overlapping)."""
    spans = sorted(spans)
    out, pos = [], 0
    for s, e, r in spans:
        if s < pos:
            continue
        out.append(text[pos:s])
        out.append(r)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def segment_text_redacted(page: Page, findings: list[Finding], settings: Settings) -> dict[int, str]:
    spans: dict[int, list] = defaultdict(list)
    for f in findings:
        if not active(f, settings):
            continue
        segs = sorted((x for x in f.segs if x[0] != "w"), key=lambda x: (page.segments[x[0]].bbox[1], page.segments[x[0]].bbox[0]))
        for i, (c, s, e) in enumerate(segs):
            spans[c].append((s, e, tok(f.token) if i == 0 else ""))
    return {sg.idx: substitute(sg.text, spans.get(sg.idx, [])) for sg in page.segments}


def page_text_from_segments(page: Page, red: dict[int, str]) -> str:
    rows: list[list] = []
    for sg in sorted(page.segments, key=lambda s: (s.bbox[1], s.bbox[0])):
        if rows and v_overlap(rows[-1][0].bbox, sg.bbox) > 0.5:
            rows[-1].append(sg)
        else:
            rows.append([sg])
    lines = []
    for r in rows:
        r.sort(key=lambda s: s.bbox[0])
        lines.append("    ".join(red.get(s.idx, s.text) for s in r))
    return "\n".join(lines)


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}


def _font(size: int):
    size = max(6, int(size))
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_redactions(img: np.ndarray, items: list[tuple[BBox, str]], style: str) -> np.ndarray:
    """items: (pixel bbox, label). Returns a new RGB array."""
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    H, W = img.shape[:2]
    for (x0, y0, x1, y1), label in items:
        h = y1 - y0
        pad = max(2.0, 0.12 * h)
        box = (max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad))
        dr.rectangle(box, fill=(0, 0, 0))
        if style == "label" and label:
            bw, bh = box[2] - box[0], box[3] - box[1]
            size = int(bh * 0.72)
            min_size = max(7, int(bh * 0.5))
            while size >= min_size:
                f = _font(size)
                tw = dr.textlength(label, font=f)
                if tw <= bw * 0.97:
                    break
                size -= 1
            if size >= min_size:
                f = _font(size)
                tw = dr.textlength(label, font=f)
                dr.text((box[0] + (bw - tw) / 2, box[1] + (bh - size) / 2 - size * 0.1), label, fill=(255, 255, 255), font=f)
            elif bw >= 6 and bh >= 6:
                # too narrow: render at a legible height and squeeze horizontally into the box
                size = max(7, int(bh * 0.7))
                f = _font(size)
                tw = int(dr.textlength(label, font=f)) + 2
                tmp = Image.new("RGB", (tw, size + 4), (0, 0, 0))
                ImageDraw.Draw(tmp).text((1, 0), label, fill=(255, 255, 255), font=f)
                tmp = tmp.resize((max(1, int(bw * 0.97)), max(1, min(int(bh), size + 4))), Image.LANCZOS)
                im.paste(tmp, (int(box[0] + bw * 0.015), int(box[1] + (bh - tmp.height) / 2)))
    return np.asarray(im)


def _expand_for_label(page: Page, box: BBox, label: str, own: set, taken: list) -> BBox:
    """Widen a redaction box into empty space so its token label is readable.

    Never covers other words, other redaction boxes, or crosses a vertical ruling line."""
    from .layout import v_line_between
    h = box[3] - box[1]
    min_fs = max(h * 0.62, 4.5 if page.kind != "image" else 9.0)
    need = pymupdf.get_text_length(label, fontname="helv", fontsize=min_fs) * 1.04 + 0.3 * h
    if box[2] - box[0] >= need:
        return box
    x0, y0, x1, y1 = box
    limit_r, limit_l = page.width, 0.0
    for w in page.words:
        if id(w) in own or v_overlap(w.bbox, box) < 0.3:
            continue
        if w.bbox[0] >= x1 - 0.5:
            limit_r = min(limit_r, w.bbox[0] - 0.25 * h)
        elif w.bbox[2] <= x0 + 0.5:
            limit_l = max(limit_l, w.bbox[2] + 0.25 * h)
    for b in taken:
        if v_overlap(b, box) < 0.3:
            continue
        if b[0] >= x1 - 0.5:
            limit_r = min(limit_r, b[0] - 0.2 * h)
        elif b[2] <= x0 + 0.5:
            limit_l = max(limit_l, b[2] + 0.2 * h)
    # stop at cell borders
    step = max(1.0, h)
    x = x1
    while x < min(limit_r, x0 + need) and not v_line_between(page, x, x + step, y0 + 0.2 * h, y1 - 0.2 * h):
        x += step
    new_x1 = min(x, limit_r, x0 + need)
    if new_x1 - x0 < need:
        x = x0
        while x > max(limit_l, new_x1 - need) and not v_line_between(page, x - step, x, y0 + 0.2 * h, y1 - 0.2 * h):
            x -= step
        x0 = max(x, limit_l, new_x1 - need)
    return (min(x0, box[0]), y0, max(new_x1, box[2]), y1)


def page_items(page: Page, findings: list[Finding], settings: Settings, include_widgets: bool,
               with_values: bool = False) -> list[tuple]:
    raw = []
    for f in findings:
        if not active(f, settings):
            continue
        if f.widget and not include_widgets:
            continue
        own = set()
        for b in f.boxes:
            for w in page.words:
                if v_overlap(w.bbox, b) > 0.5 and w.bbox[0] < b[2] and w.bbox[2] > b[0]:
                    own.add(id(w))
        for b in merge_line_boxes(f.boxes):
            raw.append((b, tok(f.token), own, bool(f.widget), f.value))
    items, taken = [], [r[0] for r in raw]
    for b, label, own, is_widget, val in raw:
        if settings.style == "label" and not is_widget:
            others = [t for t in taken if t is not b]
            b = _expand_for_label(page, b, label, own, others)
        items.append((b, label, val) if with_values else (b, label))
    return items


# --------------------------------------------------------------------------- images
def render_image_doc(doc: Document, out_dir: Path, settings: Settings) -> list[Path]:
    outs = []
    src_ext = Path(doc.path).suffix.lower()
    photo = src_ext in (".jpg", ".jpeg", ".heic", ".heif", ".jfif", ".webp")
    stem = doc.out_name or Path(doc.doc_id).with_suffix("")
    for page in doc.pages:
        fs = [f for f in doc.findings if f.page == page.index]
        items = [((b[0] * page.img_scale, b[1] * page.img_scale, b[2] * page.img_scale, b[3] * page.img_scale), t)
                 for b, t in page_items(page, fs, settings, include_widgets=True)]
        red = draw_redactions(page.image, items, settings.style)
        name = f"{stem}" + (f"_p{page.index + 1}" if len(doc.pages) > 1 else "")
        path = out_dir / (name + (".jpg" if photo else ".png"))
        path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.fromarray(red)
        if photo:
            im.save(path, quality=92, optimize=True)   # fresh file: no EXIF / GPS
        else:
            im.save(path, optimize=True)
        outs.append(path)
    return outs


# --------------------------------------------------------------------------- PDFs
def _fit_fontsize(text: str, rect: pymupdf.Rect, fontname: str = "helv") -> float:
    if not text:
        return 0
    w1 = pymupdf.get_text_length(text, fontname=fontname, fontsize=1)
    fs = min(rect.height * 0.78, (rect.width * 0.96) / max(w1, 1e-6))
    return fs if fs >= 1.0 else 0   # tiny is fine: it is real text the LLM (and fill) can read


def _widget_replacement(value: str, fs: list[Finding], settings: Settings) -> tuple[str, bool]:
    spans = []
    for f in fs:
        if not active(f, settings):
            continue
        for c, s, e in f.segs:
            if c == "w":
                spans.append((s, e, tok(f.token)))
    if not spans:
        return value, False
    return substitute(value, spans), True


def prepare_pdf(path: str) -> pymupdf.Document:
    """Open a PDF exactly the way ingest saw it (rotation removed, annotations flattened)."""
    doc = pymupdf.open(path)
    for p in doc:
        if p.rotation:
            p.remove_rotation()
    try:
        if any(True for p in doc for a in (p.annots() or [])):
            doc.bake(annots=True, widgets=False)
    except Exception as e:
        log.warning("annotation flattening failed for %s: %s", path, e)
    return doc


def render_pdf_doc(doc: Document, out_path: Path, settings: Settings) -> Path:
    src = prepare_pdf(doc.path)
    by_page: dict[int, list[Finding]] = defaultdict(list)
    for f in doc.findings:
        by_page[f.page].append(f)

    # 1) fillable fields: replace identifying values with tokens (regenerates appearance streams)
    replaced: dict[int, list] = defaultdict(list)
    for page in doc.pages:
        p = src[page.index]
        fs = by_page.get(page.index, [])
        wf: dict[str, list[Finding]] = defaultdict(list)
        for f in fs:
            if f.widget:
                wf[f.widget].append(f)
        to_delete = []
        for w in list(p.widgets() or []):
            if w.field_name not in wf:
                continue
            val = str(w.field_value or "")
            new, changed = _widget_replacement(val, wf[w.field_name], settings)
            if not changed:
                continue
            # identifiers found in the page-text copy of this field's value (fillable PDFs expose both)
            wr = w.rect
            for f in fs:
                if f.widget or not active(f, settings) or not f.boxes:
                    continue
                cx, cy = (f.boxes[0][0] + f.boxes[0][2]) / 2, (f.boxes[0][1] + f.boxes[0][3]) / 2
                if wr.x0 - 1 <= cx <= wr.x1 + 1 and wr.y0 - 1 <= cy <= wr.y1 + 1 and f.value and f.value in new:
                    new = new.replace(f.value, tok(f.token))
            # remove the field entirely (value + appearance stream) and draw the tokenised value ourselves
            # after flattening.  (Setting an empty value is silently ignored by MuPDF, and regenerated
            # appearances clip long tokens.)
            to_delete.append(w)
            replaced[page.index].append((tuple(w.rect), new))
        for w in to_delete:
            try:
                p.delete_widget(w)
            except Exception as e:  # fall back: redact the widget area in the content after baking
                log.warning("widget delete failed (%s): %s", w.field_name, e)
                p.add_redact_annot(w.rect, fill=(0, 0, 0))
    # 2) flatten forms + annotations into page content (so nothing hides in /AP or /V)
    try:
        src.bake(annots=True, widgets=True)
    except Exception as e:
        log.warning("bake failed: %s", e)
    # 3) true redaction of page content
    for page in doc.pages:
        p = src[page.index]
        fs = by_page.get(page.index, [])
        if page.kind == "pdf_scan":
            continue
        done = replaced.get(page.index, [])
        todo = []
        # values that lived in rewritten form fields are gone from the content already
        done = [(r, nv) for r, nv in done]
        for b, label, fval in page_items(page, fs, settings, include_widgets=False, with_values=True):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r, nv in done):
                continue   # value lived in a form field that was cleared and is redrawn with its token
            h = b[3] - b[1]
            # PDF text boxes span the full font height and touch the neighbouring lines; MuPDF deletes
            # every glyph a redaction rect intersects, so inset vertically (the target glyphs are still
            # removed, adjacent lines are never touched) and do not pad horizontally.
            p.add_redact_annot(pymupdf.Rect(b[0], b[1] + 0.17 * h, b[2], b[3] - 0.17 * h), fill=(0, 0, 0), cross_out=False)
            todo.append((b, label))
        if todo:
            try:
                p.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                                   graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                                   text=pymupdf.PDF_REDACT_TEXT_REMOVE)
            except Exception as e:
                # Malformed page content that MuPDF cannot edit. Do not trust the half-edited page:
                # it is rebuilt below as a redacted picture of the original.
                log.warning("%s page %d cannot be edited (%s); writing it as a redacted image",
                            doc.doc_id, page.index + 1, e)
                page.rasterized = True
                continue
            # draw the visible box + token ourselves (redaction-annotation text is silently dropped when tight)
            for b, label in todo:
                h = b[3] - b[1]
                box = pymupdf.Rect(b[0], b[1] + 0.07 * h, b[2], b[3] - 0.07 * h)
                p.draw_rect(box, color=None, fill=(0, 0, 0), overlay=True)
                if settings.style == "label":
                    fsz = _fit_fontsize(label, box)
                    if fsz:
                        tw = pymupdf.get_text_length(label, fontname="helv", fontsize=fsz)
                        base = box.y1 - (box.height - fsz) / 2 - fsz * 0.2
                        p.insert_text((box.x0 + (box.width - tw) / 2, base), label, fontsize=fsz,
                                      fontname="helv", color=(1, 1, 1), overlay=True)
        for r, nv in done:
            _draw_field_value(p, pymupdf.Rect(r), nv, settings)
    # 4) rebuild into a clean document (drops metadata, outlines, JS, attachments, links, annotations)
    out = pymupdf.open()
    for page in doc.pages:
        if page.kind == "pdf_scan" or page.rasterized or settings.rasterize_pdf:
            _raster_page(out, src, page, by_page.get(page.index, []), settings)
        else:
            out.insert_pdf(src, from_page=page.index, to_page=page.index, links=False, annots=False, widgets=False)
    out.set_metadata({})
    try:
        out.del_xml_metadata()
    except Exception:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, garbage=4, deflate=True, clean=True, no_new_id=True)
    out.close()
    src.close()
    return out_path


def _draw_field_value(p: pymupdf.Page, rect: pymupdf.Rect, value: str, settings: Settings) -> None:
    """Redrawn form-field content: grey box, tokenised value (multi-line aware), always complete."""
    lines = [ln for ln in value.splitlines() if ln.strip()] or [""]
    if settings.style == "black":
        p.draw_rect(rect, color=None, fill=(0, 0, 0), overlay=True)
        return
    p.draw_rect(rect, color=None, fill=(0.88, 0.88, 0.88), overlay=True)
    n = len(lines)
    lh = rect.height / n
    fs = min(10.0, lh * 0.72)
    for ln in lines:
        w1 = pymupdf.get_text_length(ln, fontname="helv", fontsize=1) or 1
        fs = min(fs, (rect.width - 3) / w1)
    fs = max(fs, 1.0)
    top = rect.y0 + (rect.height - n * fs * 1.18) / 2
    for i, ln in enumerate(lines):
        base = top + (i + 1) * fs * 1.18 - fs * 0.25
        p.insert_text((rect.x0 + 1.5, base), ln, fontsize=fs, fontname="helv", color=(0.05, 0.05, 0.3), overlay=True)


def _raster_page(out: pymupdf.Document, src: pymupdf.Document, page: Page, fs: list[Finding], settings: Settings) -> None:
    """Image-only page: redacted pixels + invisible text layer of the redacted text."""
    if page.kind == "pdf_scan" or page.rasterized:
        if page.rasterized:
            from .ingest import render_original
            img = render_original(src.name, page.index, max(150, settings.ocr_dpi))
            scale = img.shape[1] / page.width
        else:
            img = page.image
            scale = page.img_scale
        items = [((b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale), t)
                 for b, t in page_items(page, fs, settings, include_widgets=True)]
        img = draw_redactions(img, items, settings.style)
    else:  # already redacted vector page -> rasterize
        pix = src[page.index].get_pixmap(dpi=max(150, settings.ocr_dpi), alpha=False)
        from .ingest import pixmap_to_array
        img = pixmap_to_array(pix)
        scale = pix.w / page.width
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", optimize=True)
    np_ = out.new_page(width=page.width, height=page.height)
    np_.insert_image(np_.rect, stream=buf.getvalue())
    red = segment_text_redacted(page, fs, settings)
    for sg in page.segments:
        t = red.get(sg.idx, sg.text)
        if not t.strip():
            continue
        h = max(2.0, sg.bbox[3] - sg.bbox[1])
        try:
            np_.insert_text((sg.bbox[0], sg.bbox[3] - 0.2 * h), t, fontsize=h * 0.85, fontname="helv", render_mode=3)
        except Exception:
            pass


# --------------------------------------------------------------------------- text export
def _reading_order_text(p: pymupdf.Page) -> str:
    """Text of a (redacted) PDF page rebuilt line by line from word positions, so tokens inserted
    by redaction sit on the same line as the words around them."""
    from .layout import group_lines
    from .models import Word
    words = [Word(text=w[4], bbox=tuple(w[:4])) for w in p.get_text("words") if w[4].strip()]
    out = []
    for line in sorted(group_lines(words), key=lambda l: sum((w.bbox[1] + w.bbox[3]) / 2 for w in l) / len(l)):
        line.sort(key=lambda w: w.bbox[0])
        h = sorted(w.height for w in line)[len(line) // 2] or 1.0
        parts = [line[0].text]
        for prev, w in zip(line, line[1:]):
            parts.append(("    " if w.bbox[0] - prev.bbox[2] > 1.5 * h else " ") + w.text)
        out.append("".join(parts))
    return "\n".join(out)



def export_text(doc: Document, outputs: list[Path], settings: Settings) -> str:
    parts = [f"# {doc.out_name or doc.doc_id} (redacted)\n"]
    if doc.kind == "pdf" and outputs:
        pdf = pymupdf.open(outputs[0])
        for page in doc.pages:
            if page.kind == "pdf_scan" or page.rasterized or settings.rasterize_pdf:
                red = segment_text_redacted(page, [f for f in doc.findings if f.page == page.index], settings)
                txt = page_text_from_segments(page, red)
            else:
                txt = _reading_order_text(pdf[page.index])
            parts.append(f"\n## Page {page.index + 1}\n\n{txt.strip()}\n")
        pdf.close()
    else:
        for page in doc.pages:
            red = segment_text_redacted(page, [f for f in doc.findings if f.page == page.index], settings)
            parts.append(f"\n## Page {page.index + 1}\n\n{page_text_from_segments(page, red).strip()}\n")
    return "".join(parts)

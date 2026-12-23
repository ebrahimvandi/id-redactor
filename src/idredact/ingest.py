"""Load PDFs and images into Page objects with words, segments and ruling masks."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from . import layout, ocr
from .config import Settings
from .models import Document, FormField, Page, Word, bbox_intersection, bbox_area

log = logging.getLogger(__name__)

try:  # iPhone photos
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif", ".heic", ".heif", ".jfif"}
SUPPORTED = PDF_EXT | IMAGE_EXT

Tick = Callable[[int, int], None]     # called before each page with (page index, number of pages)


def _no_tick(page: int, pages: int) -> None:
    pass


FIELD_KIND = {
    pymupdf.PDF_WIDGET_TYPE_TEXT: "text",
    pymupdf.PDF_WIDGET_TYPE_CHECKBOX: "checkbox",
    pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON: "radio",
    pymupdf.PDF_WIDGET_TYPE_COMBOBOX: "combobox",
    pymupdf.PDF_WIDGET_TYPE_LISTBOX: "listbox",
}


def list_inputs(folder: str | Path | list[Path]) -> list[Path]:
    """Supported files in a folder, a single file, or an explicit list of files."""
    if isinstance(folder, (list, tuple)):
        return sorted({p for f in folder for p in list_inputs(f)})
    folder = Path(folder)
    if folder.is_file():
        return [folder] if folder.suffix.lower() in SUPPORTED else []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
                  and not p.name.startswith("~$"))


def plan_inputs(source: str | Path | list[Path]) -> tuple[list[Path], list[str]]:
    """The files a run will read, in order, and the doc_id of each (its path below the common folder)."""
    files = list_inputs(source)
    if isinstance(source, (list, tuple)):
        root = Path(os.path.commonpath([p.parent for p in files])) if files else Path()
    else:
        root = Path(source)
        if root.is_file():
            root = root.parent
    return files, [doc_id_for(p, root) for p in files]


def doc_id_for(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    return str(rel).replace("\\", "/")


def pixmap_to_array(pix: pymupdf.Pixmap) -> np.ndarray:
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        a = a[:, :, :3]
    elif pix.n == 1:
        a = np.repeat(a, 3, axis=2)
    return np.ascontiguousarray(a)


def _ocr_into_page(page: Page, img: np.ndarray, scale: float, existing: list[Word] | None = None) -> list[list[Word]]:
    """OCR ``img`` (rendered at ``scale`` px/unit) and return line groups in page units."""
    up = 1.0
    h, w = img.shape[:2]
    if max(h, w) < 1600:  # small screenshots: upsample for better recognition
        import cv2
        up = 2.0
        img = cv2.resize(img, (int(w * up), int(h * up)), interpolation=cv2.INTER_CUBIC)
    lines = ocr.ocr_image(img)
    lines = _dedupe_ocr(lines)
    f = 1.0 / (scale * up)
    out = []
    for line in lines:
        conv = []
        for wd in line:
            b = (wd.bbox[0] * f, wd.bbox[1] * f, wd.bbox[2] * f, wd.bbox[3] * f)
            if existing:
                # skip OCR words duplicated by an existing text-layer word
                if any(bbox_intersection(b, e.bbox) > 0.4 * min(bbox_area(b), bbox_area(e.bbox)) for e in existing):
                    continue
            conv.append(Word(text=wd.text, bbox=b, conf=wd.conf, size=b[3] - b[1], origin="ocr"))
        if conv:
            out.append(conv)
    page.ocr_used = True
    return out


def _dedupe_ocr(lines: list[list[Word]]) -> list[list[Word]]:
    """OCR sometimes reads the same glyphs twice in overlapping boxes ('8' and '3 7 9 ...' both
    covering one digit). Drop a word mostly covered by a more confident / longer word."""
    allw = [w for l in lines for w in l]
    drop = set()
    for i, a in enumerate(allw):
        for b in allw[i + 1:]:
            inter = bbox_intersection(a.bbox, b.bbox)
            if inter <= 0:
                continue
            small = min(bbox_area(a.bbox), bbox_area(b.bbox)) or 1.0
            if inter / small >= 0.45:
                loser = a if (len(a.text), a.conf) < (len(b.text), b.conf) else b
                drop.add(id(loser))
    if not drop:
        return lines
    return [[w for w in l if id(w) not in drop] for l in lines if any(id(w) not in drop for w in l)]


def _flatten_annots(src: pymupdf.Document, path) -> None:
    """Flatten annotations (comments, "Fill & Sign" FreeText, stamps) so their text is
    scanned like page text; render.py flattens identically before redacting."""
    try:
        if any(True for p in src for a in (p.annots() or [])):
            src.bake(annots=True, widgets=False)
    except Exception as e:
        log.warning("annotation flattening failed for %s: %s", path, e)


def render_original(path: str | Path, index: int, dpi: int) -> np.ndarray:
    """Pixels of one untouched PDF page, rendered the way load_pdf saw it."""
    with pymupdf.open(path) as src:
        _flatten_annots(src, path)
        p = src[index]
        if p.rotation:
            p.remove_rotation()
        return pixmap_to_array(p.get_pixmap(dpi=dpi, alpha=False))


def drop_images(d: Document) -> None:
    """Free the page pixels (several MB per page). They are re-created by load_images, so a
    run over hundreds of documents only ever holds one document's images."""
    for page in d.pages:
        page.image = page.hmask = page.vmask = None


def load_images(d: Document) -> None:
    """Re-create the pixels and ruling-line masks released by drop_images."""
    if d.kind == "pdf":
        with pymupdf.open(d.path) as src:
            _flatten_annots(src, d.path)
            for page in d.pages:
                p = src[page.index]
                if p.rotation:
                    p.remove_rotation()
                page.image = pixmap_to_array(p.get_pixmap(dpi=page.dpi, alpha=False))
                layout.compute_line_masks(page)
    else:
        for page, arr in zip(d.pages, _image_frames(Path(d.path)), strict=True):
            page.image = ocr.rotate_image(arr, page.rotation)
            layout.compute_line_masks(page)


def load_pdf(path: Path, doc_id: str, settings: Settings, tick: Tick = _no_tick) -> Document:
    d = Document(path=str(path), doc_id=doc_id, kind="pdf")
    with pymupdf.open(path) as src:     # closed even if the run is stopped between two pages
        if src.needs_pass:
            d.error = "PDF is password protected"
            return d
        _flatten_annots(src, path)
        _load_pdf_pages(src, d, settings, tick)
    return d


def _load_pdf_pages(src: pymupdf.Document, d: Document, settings: Settings, tick: Tick) -> None:
    doc_id = d.doc_id
    for pno in range(src.page_count):
        tick(pno, src.page_count)
        p = src[pno]
        if p.rotation:
            p.remove_rotation()
        W, H = p.rect.width, p.rect.height
        raw = p.get_text("words")
        words = [Word(text=t[4], bbox=(t[0], t[1], t[2], t[3]), size=t[3] - t[1], origin="text", block=t[5])
                 for t in raw if t[4].strip()]
        img_cover = 0.0
        for info in p.get_image_info():
            img_cover += bbox_area(tuple(info["bbox"])) / max(1.0, W * H)
        n_chars = sum(len(w.text) for w in words)
        scanned = n_chars < 25 and img_cover > 0.2
        mixed = (not scanned) and img_cover > 0.3
        dpi = settings.ocr_dpi if (scanned or mixed) else 110
        pix = p.get_pixmap(dpi=dpi, alpha=False)
        img = pixmap_to_array(pix)
        scale = pix.w / W
        page = Page(doc_id=doc_id, index=pno, width=W, height=H,
                    kind="pdf_scan" if scanned else "pdf_text", image=img, img_scale=scale, dpi=dpi)
        groups = None
        if scanned:
            groups = _ocr_into_page(page, img, scale)
            page.words = [w for g in groups for w in g]
        else:
            page.words = words
            if mixed:
                extra = _ocr_into_page(page, img, scale, existing=words)
                if extra:
                    page.words = words + [w for g in extra for w in g]
        # form fields
        for wdg in p.widgets() or []:
            kind = FIELD_KIND.get(wdg.field_type, "other")
            val = wdg.field_value
            if isinstance(val, bool):
                val = "On" if val else ""
            page.fields.append(FormField(
                name=wdg.field_name or "", rect=tuple(wdg.rect), value=str(val or ""),
                kind=kind, maxlen=int(wdg.text_maxlen or 0), xref=wdg.xref))
        layout.compute_line_masks(page)       # ruling lines first: segments never cross cell borders
        if scanned:
            layout.build_segments(page, groups)
        else:
            _pdf_segments(page, raw, mixed)
        d.pages.append(page)


def _pdf_segments(page: Page, raw, mixed: bool) -> None:
    """Segments for a digital page: visual lines, split at large gaps or PDF block changes."""
    groups = layout.group_lines([w for w in page.words if w.origin == "text"])
    if mixed:
        groups += layout.group_lines([w for w in page.words if w.origin == "ocr"])
    layout.build_segments(page, groups, gap_factor=1.6)


def _image_frames(path: Path) -> list[np.ndarray]:
    im = Image.open(path)
    frames = []
    try:
        n = getattr(im, "n_frames", 1)
    except Exception:
        n = 1
    for i in range(n):
        try:
            im.seek(i)
        except EOFError:
            break
        fr = ImageOps.exif_transpose(im.copy())
        frames.append(np.ascontiguousarray(np.array(fr.convert("RGB"))))
    im.close()
    return frames


def load_image_file(path: Path, doc_id: str, settings: Settings, tick: Tick = _no_tick) -> Document:
    d = Document(path=str(path), doc_id=doc_id, kind="image")
    frames = _image_frames(path)
    for i, arr in enumerate(frames):
        tick(i, len(frames))
        rot = ocr.detect_rotation(arr)
        arr = ocr.rotate_image(arr, rot)
        h, w = arr.shape[:2]
        page = Page(doc_id=doc_id, index=i, width=float(w), height=float(h), kind="image",
                    image=arr, img_scale=1.0, rotation=rot)
        groups = _ocr_into_page(page, arr, 1.0)
        page.words = [wd for g in groups for wd in g]
        layout.compute_line_masks(page)
        layout.build_segments(page, groups)
        d.pages.append(page)
    return d


def load_document(path: Path, root: Path, settings: Settings, tick: Tick = _no_tick) -> Document:
    doc_id = doc_id_for(path, root)
    try:
        if path.suffix.lower() in PDF_EXT:
            return load_pdf(path, doc_id, settings, tick)
        return load_image_file(path, doc_id, settings, tick)
    except Exception as e:  # keep going on other files
        log.exception("failed to load %s", path)
        return Document(path=str(path), doc_id=doc_id, kind="?", error=f"{type(e).__name__}: {e}")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

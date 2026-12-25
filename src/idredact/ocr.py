"""Local OCR (RapidOCR / PP-OCR ONNX models, runs fully offline on CPU)."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version

import numpy as np

from .models import Word

log = logging.getLogger(__name__)

_ENGINE = None
_LOCK = threading.RLock()  # re-entrant: ocr_image holds it while _engine() initialises
_PARAMS = {
    "Global.max_side_len": 3200,
    "Global.log_level": "error",
    "Global.text_score": 0.45,
    "Det.box_thresh": 0.45,
}
_SAVED = threading.local()  # per thread: filling forms in another thread must not end up in a run's progress


@contextmanager
def saved_pages(store):
    """Within this block, ocr_image keeps its results in ``store`` (resume.Progress) and reuses them."""
    _SAVED.store = store
    try:
        yield
    finally:
        _SAVED.store = None


def _engine():
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            import onnxruntime
            onnxruntime.disable_telemetry_events()      # no usage reports to Microsoft
            from rapidocr import RapidOCR
            _ENGINE = RapidOCR(params=dict(_PARAMS))
        return _ENGINE


_POOL = ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)), thread_name_prefix="ocr")


def _recognize(model, args):
    """Same as ``model(args)``, about three times as fast: the batches the model would read one after
    the other are read side by side. They are made up in the same way, so the readings are identical."""
    from rapidocr.ch_ppocr_rec.typings import TextRecInput, TextRecOutput
    imgs = [args.img] if isinstance(args.img, np.ndarray) else list(args.img)
    n = model.rec_batch_num
    if len(imgs) <= n:
        return model(args)
    order = np.argsort(np.array([im.shape[1] / float(im.shape[0]) for im in imgs]))
    batches = [order[i:i + n] for i in range(0, len(order), n)]
    results = _POOL.map(lambda b: model(TextRecInput(img=[imgs[i] for i in b], return_word_box=args.return_word_box)), batches)
    out = [None] * len(imgs)
    for batch, res in zip(batches, results):
        words = res.word_results or [None] * len(batch)
        for i, *line in zip(batch, res.txts, res.scores, words):
            out[i] = line
    txts, scores, words = zip(*out)
    return TextRecOutput(imgs=args.img, txts=txts, scores=scores, word_results=words, elapse=0.0)


def read_strips(strips: list[np.ndarray], line_cache: "LineCache") -> list[str]:
    """The text of pictures that each hold one line of text."""
    from rapidocr.ch_ppocr_rec.typings import TextRecInput
    if not strips:
        return []
    with _LOCK:
        model = _engine()._load_rec_model()
        return list(line_cache.recognize(model, TextRecInput(img=strips, return_word_box=True)).txts)


class LineCache:
    """Readings of text lines, keyed by their exact pixels. Holds results only, in memory only."""

    def __init__(self):
        self._read: dict = {}

    def recognize(self, model, args):
        """Stand-in for ``model(args)`` that only runs the model on lines not read before."""
        from rapidocr.ch_ppocr_rec.typings import TextRecInput, TextRecOutput
        keys = [(im.shape, hashlib.sha256(im.tobytes()).digest()) for im in args.img]
        new = {k: im for k, im in zip(keys, args.img) if k not in self._read}
        if new:
            res = _recognize(model, TextRecInput(img=list(new.values()), return_word_box=args.return_word_box))
            self._read.update(zip(new, zip(res.txts, res.scores, res.word_results)))
        txts, scores, words = zip(*(self._read[k] for k in keys))
        return TextRecOutput(imgs=args.img, txts=txts, scores=scores, word_results=words, elapse=0.0)


def _quad_bbox(q) -> tuple[float, float, float, float]:
    a = np.asarray(q, dtype=float).reshape(-1, 2)
    return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))


def _split_line(text: str, score: float, quad) -> list[tuple[str, float, tuple]]:
    """Fallback when per-word boxes are unavailable: split proportionally to characters."""
    x0, y0, x1, y1 = _quad_bbox(quad)
    n = max(1, len(text))
    cw = (x1 - x0) / n
    out = []
    for m in re.finditer(r"\S+", text):
        out.append((m.group(), score, (x0 + cw * m.start(), y0, x0 + cw * m.end(), y1)))
    return out


def ocr_image(img: np.ndarray, line_cache: LineCache | None = None) -> list[list[Word]]:
    """OCR an RGB uint8 image. Returns a list of lines, each a list of Words (pixel coords).

    With ``line_cache``, lines whose pixels were already read through that cache are not read again."""
    store = getattr(_SAVED, "store", None)
    if store is None:
        return _read(img, line_cache)
    h = hashlib.sha256(f"{version('rapidocr')} {_PARAMS} {img.shape}".encode())
    h.update(np.ascontiguousarray(img))
    key = h.hexdigest()
    saved = store.get(key)
    if saved is not None:
        return [[Word(text=t, bbox=tuple(b), conf=c, size=z, origin="ocr") for t, b, c, z in line] for line in saved]
    lines = _read(img, line_cache)
    store.put(key, [[(w.text, w.bbox, w.conf, w.size) for w in line] for line in lines])
    return lines


def _read(img: np.ndarray, line_cache: LineCache | None = None) -> list[list[Word]]:
    with _LOCK:
        engine = _engine()
        model = engine._load_rec_model()
        engine.text_rec = lambda args: line_cache.recognize(model, args) if line_cache else _recognize(model, args)
        try:
            res = engine(img, return_word_box=True)
        finally:
            engine.text_rec = model
    if res is None or res.txts is None:
        return []
    lines: list[list[Word]] = []
    word_results = getattr(res, "word_results", None) or [None] * len(res.txts)
    import unicodedata
    for li, (txt, score, quad) in enumerate(zip(res.txts, res.scores, res.boxes)):
        txt = unicodedata.normalize("NFKC", txt)   # full-width digits / letters -> ASCII
        wr = word_results[li] if li < len(word_results) else None
        items = []
        if wr:
            # word_results can contain per-character items for CJK; merge into space-separated words
            for t, s, q in wr:
                if t is None or not str(t).strip():
                    continue
                items.append((unicodedata.normalize("NFKC", str(t)), float(s), _quad_bbox(q)))
            # sanity: joined words should reproduce the line text (ignoring spaces)
            if re.sub(r"\s", "", "".join(i[0] for i in items)) != re.sub(r"\s", "", txt):
                items = _split_line(txt, float(score), quad)
        else:
            items = _split_line(txt, float(score), quad)
        # words may still contain internal spaces -> split proportionally
        line = []
        for t, s, bb in items:
            parts = list(re.finditer(r"\S+", t))
            if len(parts) <= 1:
                line.append(Word(text=t.strip(), bbox=bb, conf=s, size=bb[3] - bb[1], origin="ocr"))
                continue
            cw = (bb[2] - bb[0]) / max(1, len(t))
            for m in parts:
                b = (bb[0] + cw * m.start(), bb[1], bb[0] + cw * m.end(), bb[3])
                line.append(Word(text=m.group(), bbox=b, conf=s, size=b[3] - b[1], origin="ocr"))
        if line:
            lines.append(line)
    return lines


def _quality(lines: list[list[Word]]) -> float:
    words = [w for l in lines for w in l]
    good = [w for w in words if len(w.text) >= 3 and re.search(r"[A-Za-z]{3}", w.text)]
    if not good:
        return 0.0
    return len(good) * float(np.mean([w.conf for w in good])) ** 4


def detect_rotation(img: np.ndarray) -> int:
    """Return the clockwise rotation (0/90/180/270) that makes the text upright."""
    import cv2
    h, w = img.shape[:2]
    scale = 1100 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    q0 = _quality(ocr_image(small))
    n_words = q0  # rough
    if n_words >= 25:
        return 0
    best, best_q = 0, q0
    for rot, code in ((90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        q = _quality(ocr_image(cv2.rotate(small, code)))
        if q > best_q * 1.5 and q > 5:
            best, best_q = rot, q
    return best


def rotate_image(img: np.ndarray, rot: int) -> np.ndarray:
    import cv2
    if rot == 0:
        return img
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot]
    return np.ascontiguousarray(cv2.rotate(img, code))

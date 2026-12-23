"""The double-check of digital pages reads only what is not real text. It must still find everything."""
from __future__ import annotations

import random

import numpy as np
import pymupdf
import pytest

from idredact import ocr
from idredact.boilerplate import load
from idredact.config import Settings
from idredact.propagate import Entity, Matcher, _tok_match
from idredact.resolve import Vault
from idredact.verify import LeakChecker

SSN, NAME = "412-55-6789", "Rosalind Fairweather"
BODY = "This is an ordinary paragraph of a digital letter, long enough to be real text on the page."


def _page():
    doc = pymupdf.open()
    p = doc.new_page()
    for i in range(12):
        p.insert_text((72, 300 + 16 * i), BODY)
    return doc, p


def _snippet(dark, size):
    d = pymupdf.open()
    q = d.new_page(width=260, height=50)
    if dark:
        q.draw_rect(q.rect, fill=(0.1, 0.1, 0.3))
    q.insert_text((10, 20), f"SSN {SSN}", fontsize=size, color=(1, 1, 1) if dark else (0, 0, 0))
    q.insert_text((10, 40), NAME, fontsize=size, color=(1, 1, 1) if dark else (0, 0, 0))
    return q


def _picture(p, dark, size):
    p.insert_image(pymupdf.Rect(72, 80, 332, 130), pixmap=_snippet(dark, size).get_pixmap(dpi=200))


def _shapes(p, dark, size):
    svg = _snippet(dark, size).get_svg_image(text_as_path=True)
    p.show_pdf_page(pymupdf.Rect(72, 80, 332, 130), pymupdf.open("pdf", pymupdf.open("svg", svg.encode()).convert_to_pdf()), 0)


def _lying_font(p, dark, size):
    """Looks right, but the file claims other letters: copying the text gives nonsense."""
    p.insert_text((82, 100), f"SSN {SSN}", fontname="cour", fontsize=size)
    p.insert_text((82, 120), NAME, fontname="cour", fontsize=size)
    doc = p.parent
    font = next(f[0] for f in p.get_fonts() if f[4] == "cour")
    cmap = doc.get_new_xref()
    doc.update_object(cmap, "<<>>")
    pairs = "\n".join(f"<{c:02x}> <{0x61 + (c * 7) % 26:04x}>" for c in range(33, 127))
    doc.update_stream(cmap, ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def\n"
                             "1 begincodespacerange <00> <ff> endcodespacerange\n94 beginbfchar\n" + pairs +
                             "\nendbfchar endcmap end end").encode())
    doc.xref_set_key(font, "ToUnicode", f"{cmap} 0 R")


@pytest.mark.parametrize("size", [8, 12, 18])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("hide", [_picture, _shapes, _lying_font])
def test_identifiers_outside_the_text_are_found(tmp_path, monkeypatch, hide, dark, size):
    if hide is _lying_font and dark:
        pytest.skip("same as light")
    doc, p = _page()
    hide(p, dark, size)
    doc.save(tmp_path / "a.pdf")
    assert SSN not in pymupdf.open(tmp_path / "a.pdf")[0].get_text()
    vault = Vault()
    vault.tokens = {"SSN": {"value": SSN, "field": "ssn", "variants": []}, "NAME": {"value": NAME, "field": "name", "variants": []}}
    sizes = []
    read = ocr.ocr_image
    monkeypatch.setattr(ocr, "ocr_image", lambda img, cache=None: sizes.append(img.shape[0] * img.shape[1]) or read(img, cache))
    leaks = LeakChecker(vault, Settings()).check_pdf(tmp_path / "a.pdf", "a.pdf")
    assert {l.field for l in leaks} == {"ssn", "name"}
    box = pymupdf.Rect(next(l.bbox for l in leaks if l.field == "ssn" and l.bbox))
    assert box.intersects(pymupdf.Rect(80, 85, 330, 105))        # where it is on the page, to redact it there
    assert sum(sizes) < 0.3 * 1700 * 2200                        # and without reading the whole page


def test_plain_text_page_needs_no_page_ocr(tmp_path, monkeypatch):
    doc, p = _page()
    p.insert_text((72, 100), f"Dear {NAME}")
    doc.save(tmp_path / "a.pdf")
    monkeypatch.setattr(ocr, "ocr_image", lambda *a: pytest.fail("page was read with OCR"))
    vault = Vault()
    vault.tokens = {"NAME": {"value": NAME, "field": "name", "variants": []}}
    assert LeakChecker(vault, Settings()).check_pdf(tmp_path / "a.pdf", "a.pdf")


def test_side_by_side_reading_is_identical():
    q = pymupdf.open().new_page()
    for i in range(20):
        q.insert_text((72, 80 + 30 * i), BODY[: 20 + 3 * i])
    pix = q.get_pixmap(dpi=150, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    engine = ocr._engine()
    model, seen = engine._load_rec_model(), []
    engine.text_rec = lambda a: seen.append(a) or model(a)
    try:
        engine(img, return_word_box=True)
    finally:
        engine.text_rec = model
    a, b = model(seen[0]), ocr._recognize(model, seen[0])
    assert len(a.txts) > 12 and tuple(a.txts) == tuple(b.txts) and tuple(a.scores) == tuple(b.scores)
    assert str(a.word_results) == str(b.word_results)


def test_name_index_misses_nothing():
    r = random.Random(1)
    words = ["SMITH", "SMYTH", "JOHN", "JON", "JOHNS", "LI", "LEE", "Q", "MARGARET", "MARGRET", "HOLLOWAY", "HOLOWAY", "ST", "ANA"]
    ents = [Entity("name", " ".join(t), None, "name", " ".join(t), t)
            for t in ([r.choice(words) for _ in range(r.randint(1, 3))] for _ in range(60))]
    m = Matcher(ents, load())
    for w in words + ["SMITHS", "HOLLOWAV", "MARGARFT", "L", "XYZ"]:
        want = {i for i, e in enumerate(ents) if any(_tok_match(w, v[0]) for v in m._variants(e))}
        assert m._starting_at(w) == want, w

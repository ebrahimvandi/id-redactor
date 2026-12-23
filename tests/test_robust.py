"""One bad file or an out-of-memory error must not spoil a whole run."""
from __future__ import annotations

import json
import re

import numpy as np
import pymupdf
from PIL import Image

from idredact.config import Settings
from idredact.ingest import drop_images, load_document, load_images
from idredact.pipeline import redact_folder
from idredact.verify import LeakChecker

SSN = "412-55-6789"


def _pdf(path, rotation=0):
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), f"SSN: {SSN}", fontsize=14)
    p.insert_text((72, 120), "Total wages 51,234.00", fontsize=14)
    p.draw_line((60, 90), (400, 90))
    p.set_rotation(rotation)
    doc.save(path)
    doc.close()


def test_uneditable_page_becomes_redacted_image(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _pdf(src / "a.pdf")

    def broken(self, *a, **k):
        raise RuntimeError("code=4: not a dict (null)")
    monkeypatch.setattr(pymupdf.Page, "apply_redactions", broken)
    s = redact_folder(src, tmp_path / "out", Settings(), progress=lambda m: None)   # includes the OCR leak check
    assert s.docs[0].error is None and s.docs[0].unverified is None and s.total_leaks == 0
    out = tmp_path / "out" / "for_llm"
    with pymupdf.open(out / "a.pdf") as d:
        text = d[0].get_text()
        assert d[0].get_images()
        pix = d[0].get_pixmap(dpi=72)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
    assert re.sub(r"\D", "", SSN) not in re.sub(r"\D", "", text)
    assert (img[58:76, 105:185].mean() < 128)            # a box really covers the number
    txt = (out / "a.txt").read_text(encoding="utf-8")
    assert SSN not in txt and "[[" in txt and "51,234.00" in txt


def test_failed_verification_keeps_vault_and_report(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    _pdf(src / "a.pdf")
    _pdf(src / "b.pdf")
    real = LeakChecker.check_pdf

    def flaky(self, path, label):
        if path.name == "a.pdf":
            raise MemoryError("bad allocation")
        return real(self, path, label)
    monkeypatch.setattr(LeakChecker, "check_pdf", flaky)
    s = redact_folder(src, tmp_path / "out", Settings(verify_ocr=False), progress=lambda m: None)
    assert [d.unverified for d in s.docs] == ["MemoryError", None]
    priv = tmp_path / "out" / "private"
    llm = tmp_path / "out" / "for_llm"
    assert not list(llm.glob("a.*")) and (priv / "needs_review" / "a.pdf").exists()
    assert (llm / "b.pdf").exists() and "# a " not in (llm / "_ALL_DOCUMENTS.txt").read_text(encoding="utf-8")
    assert SSN in json.dumps(json.loads((priv / "vault.json").read_text(encoding="utf-8")))
    report = (priv / "review.html").read_text(encoding="utf-8")
    assert "1 file(s) not verified" in report and report.count("<figure>") == 4


def test_images_are_recreated_identically(tmp_path):
    for rot in (0, 90):
        _pdf(tmp_path / f"r{rot}.pdf", rot)
    with pymupdf.open(tmp_path / "r0.pdf") as d:
        pix = d[0].get_pixmap(dpi=100)
        Image.frombytes("RGB", (pix.w, pix.h), pix.samples).save(tmp_path / "scan.png")
    for name in ("r0.pdf", "r90.pdf", "scan.png"):
        d = load_document(tmp_path / name, tmp_path, Settings())
        before = [(p.image, p.hmask, p.vmask) for p in d.pages]
        drop_images(d)
        assert d.pages[0].image is None
        load_images(d)
        for p, old in zip(d.pages, before):
            for new, o in zip((p.image, p.hmask, p.vmask), old):
                assert np.array_equal(new, o), name


def test_leaking_file_never_reaches_for_llm(tmp_path, monkeypatch):
    from idredact import pipeline
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    _pdf(src / "a.pdf")
    st = lambda: Settings(verify_ocr=False)
    redact_folder(src, out, st(), progress=lambda m: None)
    assert (out / "for_llm" / "a.pdf").exists()
    # second run: redaction silently does nothing and re-redaction cannot repair it
    monkeypatch.setattr(pipeline, "render_pdf_doc", lambda d, path, s: (
        path.parent.mkdir(parents=True, exist_ok=True), path.write_bytes((src / "a.pdf").read_bytes()), path)[-1])
    monkeypatch.setattr(pipeline, "_remediate", lambda *a: None)
    s = redact_folder(src, out, st(), progress=lambda m: None)
    assert s.docs[0].held and s.docs[0].leaks
    assert sorted(p.name for p in (out / "for_llm").iterdir()) == ["_ALL_DOCUMENTS.txt", "_INSTRUCTIONS_FOR_LLM.txt"]
    assert SSN not in (out / "for_llm" / "_ALL_DOCUMENTS.txt").read_text(encoding="utf-8")


def test_check_finds_identifiers_detection_missed():
    from idredact.resolve import Vault
    c = LeakChecker(Vault(), Settings())
    assert [f for _, f, _ in c.check_text(f"see {SSN} or jo@example.com", False)] == ["ssn", "email"]
    assert c.check_text("[[TAXPAYER_SSN]] wages 51,234.00 on 01/31/2026", False) == []


def test_output_names(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    _pdf(src / f"w2 {SSN}.pdf")
    _pdf(src / "w2.pdf")
    with pymupdf.open(src / "w2.pdf") as d:
        d[0].get_pixmap(dpi=100).save(src / "w2.png")
    s = redact_folder(src, out, Settings(verify_ocr=False), progress=lambda m: None)
    assert not any(d.held or d.error for d in s.docs)
    names = {p.name for p in (out / "for_llm").iterdir() if not p.name.startswith("_")}
    assert names == {"document_001.pdf", "document_001.txt", "w2.pdf", "w2.txt", "w2_png.png", "w2_png.txt"}
    assert SSN not in "".join(p.read_text(encoding="utf-8") for p in (out / "for_llm").glob("*.txt"))


def test_line_cache_rereads_only_changed_lines(tmp_path):
    from idredact import ocr
    _pdf(tmp_path / "a.pdf")
    with pymupdf.open(tmp_path / "a.pdf") as d:
        pix = d[0].get_pixmap(dpi=200)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n).copy()
    text = lambda ls: [" ".join(w.text for w in l) for l in ls]
    cache = ocr.LineCache()
    plain = ocr.ocr_image(img)
    assert ocr.ocr_image(img, cache) == plain          # same words, boxes and confidences
    n = len(cache._read)
    assert ocr.ocr_image(img, cache) == plain and len(cache._read) == n
    img[270:350, 180:900] = 255                         # wipe the wages line, leaving the SSN line alone
    with pymupdf.open() as d:                           # and print another number there
        p = d.new_page()
        p.insert_text((72, 120), "SSN: 987-65-4321", fontsize=14)
        pix = p.get_pixmap(dpi=200)
        new = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
    img[270:350, 180:900] = new[270:350, 180:900]
    got = text(ocr.ocr_image(img, cache))
    assert any("987-65-4321" in t for t in got) and not any("51,234" in t for t in got)
    assert got == text(ocr.ocr_image(img))              # a new identifier is never hidden by the cache

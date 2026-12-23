"""Pause, stop / resume, skip, and saving files before the double-check."""
from __future__ import annotations

import json
import threading

import pymupdf
import pytest

from idredact import ocr, pipeline
from idredact.config import Settings
from idredact.control import RunControl
from idredact.pipeline import redact_folder
from idredact.resume import read_info

SSN = "412-55-6789"


def _doc(path, scan=False, pages=1):
    doc = pymupdf.open()
    for n in range(pages):
        doc.new_page(width=400, height=200).insert_text((40, 72), f"SSN: {SSN}   page {n + 1} of {path.stem}", fontsize=14)
    if scan:        # pages that are only a picture
        pics = [p.get_pixmap(dpi=150) for p in doc]
        doc = pymupdf.open()
        for pic in pics:
            doc.new_page(width=400, height=200).insert_image((0, 0, 400, 200), pixmap=pic)
    doc.save(path)


@pytest.fixture
def src(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    _doc(folder / "a.pdf")
    _doc(folder / "b.pdf", scan=True, pages=2)
    _doc(folder / "c.pdf")
    return folder


_READ: dict = {}


@pytest.fixture(autouse=True)
def reads(monkeypatch):
    """Lists the pages OCR was asked for. Really reads each distinct picture once for all tests (slow)."""
    real, calls = ocr._read, []

    def read(img, line_cache=None):
        calls.append(img.shape)
        key = (img.shape, img.tobytes())
        if key not in _READ:
            _READ[key] = real(img, line_cache)
        return _READ[key]
    monkeypatch.setattr(ocr, "_read", read)
    return calls


def _run(src, out, ctl=None, **kw):
    st = kw.pop("st", None) or Settings()
    return redact_folder(src, out, st, progress=lambda m: None, control=ctl, **kw)


def _names(folder):
    return {p.name for p in folder.glob("*") if not p.name.startswith("_")}


def _stop_at(doc_id, status, page=None):
    def on_event(d, s, info):
        if (d, s) == (doc_id, status) and page in (None, info.get("page")):
            ctl.stop()
    ctl = RunControl(on_event)
    return ctl


def test_stop_and_resume(src, tmp_path, reads):
    plain = _run(src, tmp_path / "plain")
    total = len(reads)
    reads.clear()
    out = tmp_path / "out"
    s = _run(src, out, _stop_at("b.pdf", "checking", page=1))        # in the middle of a file
    assert s.stopped and len(reads) < total
    assert _names(out / "for_llm") == {"a.pdf", "a.txt"} and not _names(out / "private" / "needs_review")
    assert "STOPPED" in (out / "for_llm" / "_IN_PROGRESS.txt").read_text()
    assert read_info(out)["read"] == 1 and read_info(out)["total"] == 3
    s = _run(src, out, _stop_at("b.pdf", "done"))                    # in the final pass
    assert s.stopped
    s = _run(src, out)
    assert not s.stopped and len(reads) == total                     # nothing was read twice
    assert not (out / "private" / "progress").exists() and not (out / "for_llm" / "_IN_PROGRESS.txt").exists()
    assert [(d.n_redacted, d.held) for d in s.docs] == [(d.n_redacted, d.held) for d in plain.docs]
    for p in (tmp_path / "plain" / "for_llm").glob("*.txt"):
        assert p.read_text(encoding="utf-8") == (out / "for_llm" / p.name).read_text(encoding="utf-8")


def test_saved_progress_is_encrypted(src, tmp_path):
    out = tmp_path / "out"
    _run(src, out, _stop_at("b.pdf", "checking"), passphrase="pw")
    pages = list((out / "private" / "progress").glob("*.page"))
    assert pages and not any(b"SSN" in p.read_bytes() for p in pages)
    for wrong in (None, "other"):
        with pytest.raises(ValueError, match="passphrase"):
            _run(src, out, passphrase=wrong)
    assert not _run(src, out, passphrase="pw").stopped
    _run(src, out / "2", _stop_at("b.pdf", "checking"), passphrase="pw")
    assert not _run(src, out / "2", resume=False).stopped            # start over needs no passphrase


def test_pause_waits(src, tmp_path):
    paused, seen = threading.Event(), []

    def on_event(d, s, info):
        seen.append((d, s))
        if (d, s) == ("a.pdf", "reading"):
            ctl.pause()
        if s == "paused":
            paused.set()
    ctl = RunControl(on_event)
    t = threading.Thread(target=_run, args=(src, tmp_path / "out", ctl))
    t.start()
    assert paused.wait(60)
    n = len(seen)
    t.join(1)
    assert t.is_alive() and len(seen) == n
    ctl.resume()
    t.join(120)
    assert not t.is_alive() and seen[-1] == (None, "report")


def test_skip_file_and_include_again(src, tmp_path):
    out = tmp_path / "out"

    def on_event(d, s, info):
        if (d, s) == ("b.pdf", "reading"):
            ctl.skip.add("b.pdf")                       # while it is being read
            ctl.skip.discard("a.pdf")                   # changed their mind
    ctl = RunControl(on_event, skip=["a.pdf"])
    s = _run(src, out, ctl)
    assert [d.skipped for d in s.docs] == [False, True, False]
    assert _names(out / "for_llm") == {"a.pdf", "a.txt", "c.pdf", "c.txt"}
    assert "Skipped by you" in (out / "private" / "review.html").read_text(encoding="utf-8")


def test_skip_in_final_pass_withdraws_early_copy(src, tmp_path):
    ctl = RunControl(lambda d, s, i: ctl.skip.add("c.pdf") if s == "final" else None)
    s = _run(src, tmp_path / "out", ctl)
    assert s.docs[2].skipped and _names(tmp_path / "out" / "for_llm") == {"a.pdf", "a.txt", "b.pdf", "b.txt"}


def test_skipped_double_check_keeps_pictures_out_of_for_llm(src, tmp_path):
    out = tmp_path / "out"
    s = _run(src, out, RunControl(skip_check=["a.pdf", "b.pdf"]))
    assert [d.unchecked for d in s.docs] == [False, True, False]      # a digital page: its text was checked
    assert _names(out / "for_llm") == {"a.pdf", "a.txt", "c.pdf", "c.txt"}
    assert _names(out / "not_double_checked") == {"b.pdf", "b.txt"}
    assert "# b " not in (out / "for_llm" / "_ALL_DOCUMENTS.txt").read_text(encoding="utf-8")
    assert not _run(src, out).docs[1].unchecked                       # a later full run moves it
    assert "b.pdf" in _names(out / "for_llm") and not (out / "not_double_checked").exists()


def test_save_before_double_check(src, tmp_path):
    out, seen = tmp_path / "out", []

    def on_event(d, s, info):
        seen.append((d, s))
        if s == "cross":        # everything is saved before the first double-check
            assert _names(out / "not_double_checked") == {f"{n}.{e}" for n in "abc" for e in ("pdf", "txt")}
            assert not _names(out / "for_llm")
    s = _run(src, out, RunControl(on_event), st=Settings(save_unchecked=True))
    assert [e for e in seen if e[1] == "saved"] and (None, "cross") in seen
    assert min(i for i, e in enumerate(seen) if e[1] == "checking") > seen.index((None, "cross"))
    assert not any(d.held or d.unchecked for d in s.docs)
    assert len(_names(out / "for_llm")) == 6 and not (out / "not_double_checked").exists()


def test_leak_found_by_double_check_withdraws_saved_copy(src, tmp_path, monkeypatch):
    real = pipeline.LeakChecker._ocr_check
    monkeypatch.setattr(pipeline.LeakChecker, "_ocr_check", lambda self, img, label, *a: (
        [pipeline.Leak(label, 0, "X", "ssn", SSN, "ocr")] if "b.pdf" in label else real(self, img, label, *a)))
    out = tmp_path / "out"
    s = _run(src, out, st=Settings(save_unchecked=True))
    assert s.docs[1].held and "b.pdf" in _names(out / "private" / "needs_review")
    assert not (out / "not_double_checked").exists() and "b.pdf" not in _names(out / "for_llm")


def test_copy_open_in_another_program(src, tmp_path, monkeypatch):
    out = tmp_path / "out"
    _run(src, out)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    real_unlink, real_replace, real_copy = pipeline.Path.unlink, pipeline.os.replace, pipeline.shutil.copy2
    busy = out / "for_llm" / "a.pdf"

    def guard(real, pick):
        def f(*a, **k):
            if pipeline.Path(a[pick]) == busy:
                raise PermissionError(13, "in use", str(busy))
            return real(*a, **k)
        return f
    monkeypatch.setattr(pipeline.Path, "unlink", guard(real_unlink, 0))
    monkeypatch.setattr(pipeline.os, "replace", guard(real_replace, 1))
    monkeypatch.setattr(pipeline.shutil, "copy2", guard(real_copy, 1))
    s = _run(src, out)
    assert s.docs[0].locked and "open in another program" in s.docs[0].error and s.docs[0].leftover == ["for_llm/a.pdf"]
    assert not s.docs[1].error and not s.docs[2].error                # the others are not affected
    assert read_info(out) and json.loads((out / "private" / "vault.json").read_text(encoding="utf-8"))


def test_page_without_readable_text_is_reported(src, tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "_read", lambda img, *a: [])
    s = _run(src, tmp_path / "out")
    assert [d.unread for d in s.docs] == [[], [0, 1], []]
    assert "No text could be read on page 1, 2" in (tmp_path / "out" / "private" / "review.html").read_text(encoding="utf-8")

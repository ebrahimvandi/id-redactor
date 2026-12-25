"""Choosing a folder or individual files."""
from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path

import pymupdf
import pytest

from idredact import gui
from idredact.config import Settings
from idredact.pipeline import redact_folder


def _pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_redact_only_selected_files(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    picked = [_pdf(src / f"{n}.pdf", "SSN: 412-55-6789") for n in ("a", "b")]
    _pdf(src / "not_picked.pdf", "SSN: 412-55-6789")
    out = tmp_path / "out"
    s = redact_folder(picked, out, Settings(verify_ocr=False), progress=lambda m: None)
    assert [d.doc_id for d in s.docs] == ["a.pdf", "b.pdf"]
    assert not any(d.error for d in s.docs)
    assert not list((out / "for_llm").glob("not_picked*"))
    assert "412-55-6789" not in (out / "for_llm" / "a.txt").read_text(encoding="utf-8")


def test_default_output(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "_cloud_roots", lambda: [])
    assert gui.default_output(tmp_path / "2026") == tmp_path / "2026_redacted"
    monkeypatch.undo()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    (tmp_path / "appdata" / "Dropbox").mkdir(parents=True)
    (tmp_path / "appdata" / "Dropbox" / "info.json").write_text(
        json.dumps({"personal": {"path": str(tmp_path)}}), encoding="utf-8")
    assert gui.default_output(tmp_path / "2026") == Path.home() / "ID Redactor" / "2026_redacted"


def test_icloud_and_other_synced_folders_on_a_mac(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "MAC", True)
    monkeypatch.setattr(gui.Path, "home", lambda: tmp_path)
    assert not gui._in_cloud(tmp_path / "Documents" / "2026")
    assert gui._in_cloud(tmp_path / "Library" / "CloudStorage" / "OneDrive-Personal" / "2026")
    (tmp_path / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "Documents").mkdir(parents=True)
    assert gui._in_cloud(tmp_path / "Documents" / "2026")           # iCloud syncs it
    assert not gui._in_cloud(tmp_path / "Desktop" / "2026")
    assert gui.default_output(tmp_path / "Documents" / "2026") == tmp_path / "ID Redactor" / "2026_redacted"


def test_source_choice(tmp_path, monkeypatch):
    try:
        app = gui.App()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    try:
        files = (str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf"))
        monkeypatch.setattr(gui.filedialog, "askopenfilenames", lambda **k: files)
        monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **k: str(tmp_path))
        app._choose_files()
        assert app._source() == [Path(f) for f in files]
        app._choose_folder()
        assert app._source() == str(tmp_path)
        app._ask_source()
        app.update()
        assert any(isinstance(w, tk.Toplevel) for w in app.winfo_children())
    finally:
        app.destroy()


def _wait(app, until, seconds=40):
    end = time.time() + seconds
    while not until():
        assert time.time() < end, app.headline.get()
        app.update()
        time.sleep(0.01)


def test_run_skip_stop_resume_in_window(tmp_path, monkeypatch):
    src = tmp_path / "docs"
    src.mkdir()
    for n in "abcd":
        _pdf(src / f"{n}.pdf", "SSN: 412-55-6789")
    monkeypatch.setattr(gui, "_cloud_roots", lambda: [])

    class Holding(gui.RunControl):      # these files are done in no time: wait after the first one
        def emit(self, doc_id, status, **info):
            if (doc_id, status) == ("a.pdf", "early"):
                self.pause()
            super().emit(doc_id, status, **info)
    monkeypatch.setattr(gui, "RunControl", Holding)
    try:
        app = gui.App()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    try:
        app._set_source(str(src))
        app.o_verify.set(False)
        _wait(app, lambda: len(app.rows) == 4)
        assert app.r_btn["text"] == "Start"
        app.table.selection_set("b.pdf")
        app._skip_files()
        assert app.rows["b.pdf"]["status"] == "skipped" and app.skip_btn["text"] == "Include again"
        app._run_redact()
        _wait(app, lambda: app.headline.get().startswith("Paused"))
        assert app.rows["a.pdf"]["status"] == "early"
        app._stop()
        _wait(app, lambda: not app.running)
        assert app.r_btn["text"] == "Resume" and app.over_btn.winfo_manager()
        app._set_source(str(src))                       # as after closing and opening the app
        _wait(app, lambda: "Resume continues it" in app.headline.get())
        assert app.rows["b.pdf"]["status"] == "skipped"
        app._run_redact()
        assert app.pause_btn.instate(["!disabled"]) and app.r_btn.instate(["disabled"])
        _wait(app, lambda: app.headline.get().startswith("Paused"))
        assert app.pause_btn["text"] == "Continue"
        app._pause()
        _wait(app, lambda: not app.running)
        assert [app.rows[f"{n}.pdf"]["status"] for n in "abcd"] == ["done", "skipped", "done", "done"]
        assert app.r_btn["text"] == "Start" and app.headline.get().startswith("Finished: 3 files")
        assert Path(app.rows["a.pdf"]["path"]).parent.name == "for_llm"
    finally:
        app.destroy()


def test_window_opens_without_theme(monkeypatch):
    def broken(*a):
        raise tk.TclError("couldn't read file")
    monkeypatch.setattr(gui.sv_ttk, "set_theme", broken)
    try:
        app = gui.App()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    app.update()
    app.destroy()


def test_fill_page_lists_results(tmp_path, monkeypatch):
    src, back = tmp_path / "docs", tmp_path / "back"
    src.mkdir()
    back.mkdir()
    _pdf(src / "a.pdf", "SSN: 412-55-6789")
    redact_folder(src, tmp_path / "out", Settings(verify_ocr=False), progress=lambda m: None)
    token = next(iter(json.loads((tmp_path / "out" / "private" / "vault.json").read_text(encoding="utf-8"))["tokens"]))
    (back / "good.txt").write_text(f"SSN [[{token.strip('[]')}]]", encoding="utf-8")
    (back / "unknown.txt").write_text("[[DEPENDENT_9_SSN]]", encoding="utf-8")
    try:
        app = gui.App()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    try:
        app._show_page("fill")
        app.f_in.set(str(back)), app.f_vault.set(str(tmp_path / "out")), app.f_out.set(str(tmp_path / "filled"))
        app._run_fill()
        _wait(app, lambda: app.f_headline.get().startswith("Finished: 2 files"))
        rows = {app.f_table.item(i, "text"): app.f_table.item(i) for i in app.f_table.get_children()}
        assert rows["good.txt"]["values"][0] == 1 and rows["good.txt"]["tags"] == ["good"]
        assert "DEPENDENT_9_SSN" in rows["unknown.txt"]["values"][2] and rows["unknown.txt"]["tags"] == ["warn"]
        assert "412-55-6789" in (tmp_path / "filled" / "good.txt").read_text(encoding="utf-8")
    finally:
        app.destroy()


def test_disclaimer_is_confirmed_once(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert not gui._terms_confirmed()

    def buttons(w):
        for c in w.winfo_children():
            if c.winfo_class() == "TButton":
                yield c
            yield from buttons(c)
    try:
        app = gui.App()
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    try:
        went_on = []
        d = app._show_terms(lambda: went_on.append(1))
        assert not went_on
        next(b for b in buttons(d) if "understand" in b["text"]).invoke()
        assert went_on and gui._terms_confirmed()
        d = app._show_terms()                           # from the side bar: only to read
        assert [b["text"] for b in buttons(d)] == ["Close"]
    finally:
        app.destroy()
    monkeypatch.setattr(gui, "TERMS", tmp_path / "new.txt")
    (tmp_path / "new.txt").write_text("changed", encoding="utf-8")
    assert not gui._terms_confirmed()                   # a changed text is shown again


def test_first_start_asks_for_the_disclaimer_first(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    try:
        app = gui.App(ask=True, terms=True)
    except tk.TclError as e:
        pytest.skip(f"no display: {e}")
    try:
        def titles():
            return [w.title() for w in app.winfo_children() if isinstance(w, tk.Toplevel)]
        _wait(app, titles, 10)
        assert titles() == ["Disclaimer"]
    finally:
        app.destroy()

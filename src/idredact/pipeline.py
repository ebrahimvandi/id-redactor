"""End-to-end redaction of a folder."""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pymupdf
from PIL import Image

from . import boilerplate, ocr
from .config import Settings
from .control import RunControl, RunInterrupt, SkipFile
from .detect import detect_page
from .ingest import PDF_EXT, drop_images, load_document, load_images, plan_inputs
from .models import Document
from .ocr import LineCache
from .propagate import Matcher, build_entities
from .render import draw_redactions, export_text, merge_line_boxes, render_image_doc, render_pdf_doc, tok
from .resume import Progress
from .resolve import Vault, assign_party_labels, assign_tokens, dedupe, fix_remainders
from .store import build_profile, find_vault, load_vault, profile_findings, save_vault
from .verify import Leak, LeakChecker

log = logging.getLogger(__name__)


UNCHECKED_NOTE = "_NOT_DOUBLE_CHECKED.txt"
MARKER = "_IN_PROGRESS.txt"


@dataclass
class DocResult:
    doc_id: str
    outputs: list[str] = field(default_factory=list)
    text_export: str = ""
    n_findings: int = 0
    n_redacted: int = 0
    leaks: list = field(default_factory=list)
    error: Optional[str] = None
    unverified: Optional[str] = None      # why the leak check could not finish for this file
    held: bool = False                    # kept out of for_llm because it did not pass the check
    unchecked: bool = False               # in not_double_checked: pages were not read again because the user skipped that
    skipped: bool = False                 # left out by the user
    unread: list[int] = field(default_factory=list)     # pages OCR got nothing from: neither redacted nor checked
    locked: bool = False                  # not written because another program has the old copy open
    leftover: list[str] = field(default_factory=list)   # outdated copies that could not be deleted (open elsewhere)


@dataclass
class Summary:
    out_dir: str
    docs: list[DocResult] = field(default_factory=list)
    vault_path: str = ""
    report_path: str = ""
    seconds: float = 0.0
    stopped: bool = False                 # by the user; the same call again continues

    @property
    def total_leaks(self) -> int:
        return sum(len(d.leaks) for d in self.docs)


@dataclass
class _Run:
    """Where a run writes and how it talks to the user."""
    out: Path
    settings: Settings
    progress: Callable[[str], None]
    control: RunControl
    final: set = field(default_factory=set)      # copies that are finished and must not be touched again

    def __post_init__(self):
        self.llm = self.out / "for_llm"                     # only copies that passed the check
        self.unchecked = self.out / "not_double_checked"    # saved before, or without, the second read
        self.priv = self.out / "private"
        self.stage = self.priv / "needs_review"             # everything is written here first

    def rel(self, path: str | Path) -> str:
        return Path(path).relative_to(self.out).as_posix()

    def copies(self, d: Document, name: str) -> list[Path]:
        """Where copies of this file may be, from this run or an earlier one."""
        exts = (".pdf", ".txt") if d.kind == "pdf" else (".png", ".jpg", ".txt")
        return [folder / (name + e) for folder in (self.llm, self.unchecked) for e in exts]


def _assign_names(docs: list[Document], checker: LeakChecker) -> None:
    """Output names: the source name, unless it holds personal data or is already taken."""
    used: set[str] = set()
    for i, d in enumerate(docs, 1):
        src = Path(d.doc_id)
        name = src.with_suffix("").as_posix()
        if checker.check_name(name):
            name = f"document_{i:03d}"
        elif name.lower() in used:           # w2.pdf next to w2.jpg
            name += "_" + src.suffix.lstrip(".").lower()
        while name.lower() in used:
            name += "_2"
        used.add(name.lower())
        d.out_name = name


def _remove(run: _Run, res: DocResult, path: str | Path) -> None:
    """Delete an outdated copy. If a viewer has it open (Windows refuses then), tell the user."""
    for wait in (0, 0.5, 1.5):
        time.sleep(wait)
        try:
            Path(path).unlink(missing_ok=True)
            return
        except PermissionError:
            continue
    if run.rel(path) not in res.leftover:
        res.leftover.append(run.rel(path))
        run.progress(f"    ! {run.rel(path)} is outdated but open in another program: close it and delete it")


def _move(run: _Run, res: DocResult, path: str, src_dir: Path, dst_dir: Path) -> str:
    if src_dir == dst_dir:
        return path
    dst = dst_dir / Path(path).relative_to(src_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(path, dst)
    except OSError:
        shutil.copy2(path, dst)
        _remove(run, res, path)
    return str(dst)


def _place(run: _Run, res: DocResult, src_dir: Path) -> None:
    """Put a checked copy where it belongs: for_llm only if it passed."""
    dst = run.stage if res.held else run.unchecked if res.unchecked else run.llm
    res.outputs = [_move(run, res, o, src_dir, dst) for o in res.outputs]
    res.text_export = _move(run, res, res.text_export, src_dir, dst)
    if res.unchecked:
        (run.unchecked / UNCHECKED_NOTE).write_text(
            "These copies are redacted and passed the quick text check, but their pages have NOT been read again\n"
            "to make sure that nothing personal is still visible. Look at every page before you share one.\n\n"
            "A file moves from here to 'for_llm' when it passes its double-check. Files whose double-check\n"
            "you skipped stay here.\n", encoding="utf-8")


def _unread_pages(d: Document) -> list[int]:
    """Pictures that are not blank, yet OCR found no text. The leak check uses the same OCR and
    would find nothing either, so only the user can tell whether something personal is on them."""
    return [p.index for p in d.pages if p.kind != "pdf_text" and not p.words and p.image is not None
            and (p.image.min(axis=2) < 128).mean() > 0.0002]


def _root_of(path: Path, doc_id: str) -> Path:
    """The folder that doc_id is relative to."""
    return path.parents[doc_id.count("/")]


def detect_documents(input_dir: Path | list[Path], settings: Settings, profile_path: Optional[str] = None,
                     progress: Callable[[str], None] = print,
                     on_detected: Optional[Callable[[Document, list[Document], list, int], None]] = None,
                     control: Optional[RunControl] = None, saved: Optional[Progress] = None
                     ) -> tuple[list[Document], list]:
    control = control or RunControl()
    files, ids = plan_inputs(input_dir)
    control.emit(None, "files", ids=ids)
    bp = boilerplate.load()
    prof, extra, never = profile_findings(profile_path)
    settings.extra_terms = list(settings.extra_terms) + extra
    settings.never_redact = list(settings.never_redact) + never
    read: dict[int, Document] = {}
    todo = list(range(len(files)))
    # skipped files stay in todo, so one that is included again before the reading ends still gets its turn
    while ready := [i for i in todo if ids[i] not in control.skip]:
        i, path, doc_id = ready[0], files[ready[0]], ids[ready[0]]
        control.checkpoint()
        progress(f"[{i + 1}/{len(files)}] reading {path.name}")

        def tick(page: int, pages: int) -> None:
            control.checkpoint(doc_id)
            control.emit(doc_id, "reading", page=page + 1, pages=pages)
        try:
            d = load_document(path, _root_of(path, doc_id), settings, tick)
            if not d.error:
                d.unread = _unread_pages(d)
                if d.unread:
                    progress(f"    ! no text could be read on page {', '.join(str(p + 1) for p in d.unread)} of {doc_id}: "
                             "look at the redacted copy yourself before sharing it")
                for page in d.pages:
                    d.findings += detect_page(page, bp, settings)
                if on_detected:
                    try:
                        on_detected(d, [*read.values(), d], prof, i + 1)
                    except Exception:
                        log.exception("preview failed")
                        progress(f"    ! no early copy of {d.doc_id}; it will be written at the end")
                        control.emit(doc_id, "read")
                else:
                    control.emit(doc_id, "read")
        except SkipFile:
            progress(f"    skipped {path.name}")
            control.emit(doc_id, "skipped")
            continue
        if d.error:
            progress(f"    ! {d.error}")
            control.emit(doc_id, "error", detail=d.error)
        drop_images(d)
        read[i] = d
        todo.remove(i)
        if saved:
            saved.update(total=len(files), read=len(read), skip=sorted(control.skip), skip_check=sorted(control.skip_check))
    for i in todo:
        kind = "pdf" if files[i].suffix.lower() in PDF_EXT else "image"
        read[i] = Document(path=str(files[i]), doc_id=ids[i], kind=kind, skipped=True)
    docs = [read[i] for i in sorted(read)]
    control.checkpoint()
    control.emit(None, "cross")
    progress("cross-checking identifiers across all documents")
    ents = build_entities([(d.doc_id, f) for d in docs for f in d.findings], settings.extra_terms, prof)
    matcher = Matcher(ents, bp)
    for d in docs:
        if d.error:
            continue
        for page in d.pages:
            d.findings += matcher.scan_page(page)
        d.findings = dedupe(d.findings, settings)
        fix_remainders(d)
    return docs, prof


def redact_folder(input_dir: str | Path | list[Path], out_dir: str | Path, settings: Optional[Settings] = None,
                  profile_path: Optional[str] = None, passphrase: Optional[str] = None,
                  progress: Callable[[str], None] = print, control: Optional[RunControl] = None,
                  resume: bool = True) -> Summary:
    """Redact everything in input_dir. If the run is stopped (through ``control`` or Ctrl+C), the same
    call continues it later: pages already read are not read again. ``resume=False`` starts over."""
    settings = settings or Settings()
    out_dir = Path(out_dir)
    saved = Progress(out_dir, passphrase, fresh=not resume)
    if control is None:
        control = RunControl(skip=saved.info.get("skip", ()), skip_check=saved.info.get("skip_check", ()))
    run = _Run(out_dir, settings, progress, control)
    run.llm.mkdir(parents=True, exist_ok=True)
    run.priv.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":      # on Mac and Linux other users of the computer can often read new folders
        try:
            run.priv.chmod(0o700)
        except OSError:         # a USB stick, for example, has no such permissions
            pass
    summary = Summary(out_dir=str(out_dir))
    try:
        with ocr.saved_pages(saved):
            _redact(run, input_dir, profile_path, passphrase, summary, saved)
    except (RunInterrupt, KeyboardInterrupt) as e:
        saved.update(skip=sorted(control.skip), skip_check=sorted(control.skip_check))
        (run.llm / MARKER).write_text(
            "Redaction was STOPPED before the end.\n\n"
            "The files in this folder were redacted and leak-checked, but only against what had been read by then.\n"
            "Start the same redaction again to continue it: pages already read are not read again.\n"
            "The result is complete, and can be filled back in, once this file has disappeared.\n", encoding="utf-8")
        progress("stopped - what was read so far is saved; start again to continue")
        summary.stopped = True
        control.emit(None, "stopped")
        if isinstance(e, KeyboardInterrupt):
            raise
        return summary
    if not any(d.locked for d in summary.docs):     # else: close the program and resume, it takes seconds
        saved.clear()
    return summary


def _redact(run: _Run, input_dir: str | Path | list[Path], profile_path: Optional[str], passphrase: Optional[str],
            summary: Summary, saved: Progress) -> None:
    t0 = time.time()
    settings, progress, control, priv, llm_dir = run.settings, run.progress, run.control, run.priv, run.llm

    # tokens (re-use an existing vault so tokens stay stable across runs)
    vault = Vault()
    if find_vault(priv):
        try:
            vault = load_vault(priv, passphrase)
        except Exception as e:
            progress(f"    ! could not reuse existing vault ({e}); starting a new one")

    ocr_cache: dict = {}
    line_cache = LineCache()
    marker = llm_dir / MARKER
    on_detected = None
    if settings.preview or settings.save_unchecked:
        marker.write_text(
            "Redaction is still running.\n\n"
            "Files already in this folder were redacted and leak-checked against everything found SO FAR.\n"
            "When the run ends, every file is re-checked against identifiers found in ALL documents and\n"
            "rewritten if needed (token names such as [[EMPLOYER_1_NAME]] can change then).\n"
            "For the final, fillable version wait until this file disappears.\n", encoding="utf-8")
        used_names: set[str] = set()

        def on_detected(d: Document, seen: list[Document], prof_: list, index: int) -> None:
            _preview_doc(run, d, [x for x in seen if not x.error], prof_, vault, used_names, ocr_cache,
                         line_cache, index)

    docs, prof = detect_documents(input_dir, settings, profile_path, progress, on_detected, control, saved)
    assign_tokens(docs, settings, vault)

    # private artefacts first: if a later step fails, the redacted files can still be filled back in
    labels = assign_party_labels(docs)
    by_party: dict = {}
    rank = {"field": 0, "label": 1, "profile": 1, "pattern": 2, "address": 3, "known": 4, "ner": 5}
    for d in docs:
        for f in sorted(d.findings, key=lambda f: rank.get(f.detector, 9)):
            if f.confidence < 0.7:
                continue   # uncertain OCR values are redacted but never used to fill forms
            if f.party and (d.doc_id, f.party) in labels:
                val = vault.tokens.get(f.token, {}).get("value") if f.token else f.value
                by_party.setdefault(labels[(d.doc_id, f.party)], {}).setdefault(f.field, val or f.value)
            elif f.party == "bank" or (f.field == "routing" and f.party is None):
                by_party.setdefault("BANK", {}).setdefault(f.field, vault.tokens.get(f.token, {}).get("value") or f.value)
    vault.profile = build_profile(vault, by_party)
    summary.vault_path = str(save_vault(vault, priv, passphrase))
    if passphrase:
        # everything holding real values lives inside the encrypted vault
        (priv / "profile.json").unlink(missing_ok=True)
    else:
        (priv / "profile.json").write_text(json.dumps(vault.profile, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_findings(docs, priv / "findings.json", settings, include_values=not passphrase)
    # Everything is written to private/needs_review and only moved to for_llm once its check passes,
    # so a leak, a failed check or a crash can never leave an unchecked file in for_llm.
    checker = LeakChecker(vault, settings)
    checker.ocr_cache, checker.line_cache = ocr_cache, line_cache
    _assign_names(docs, checker)
    control.emit(None, "final")
    for i, d in enumerate(docs, 1):
        res = DocResult(doc_id=d.doc_id, error=d.error, skipped=d.skipped, unread=d.unread)
        summary.docs.append(res)
        control.checkpoint()
        try:
            _finish_doc(run, d, res, checker, vault, f"[{i}/{len(docs)}]")
        except SkipFile:
            res = summary.docs[-1] = DocResult(doc_id=d.doc_id, skipped=True, leftover=res.leftover)
            progress(f"    skipped {d.doc_id}")
            for old in run.copies(d, d.out_name) + _preview_files(d):
                if str(old) not in run.final:
                    _remove(run, res, old)
        except PermissionError as e:
            res.locked, res.held, res.unchecked = True, False, False
            res.error = f"{Path(e.filename2 or e.filename or d.out_name).name} is open in another program: close it and resume"
            progress(f"    ! {d.doc_id}: {res.error}")
        if not (res.held or res.error or res.skipped):
            run.final.update(res.outputs + [res.text_export])
        control.emit(d.doc_id, _status(res), path=res.outputs[0] if res.outputs else None, redacted=res.n_redacted,
                     detail=res.error or res.unverified, leaks=len(res.leaks), leftover=res.leftover,
                     unread=res.unread)

    _write_llm_helpers(summary, vault, llm_dir, settings)
    note = run.unchecked / UNCHECKED_NOTE
    if run.unchecked.exists() and not any(p.is_file() and p != note for p in run.unchecked.rglob("*")):
        note.unlink(missing_ok=True)
        for folder in sorted((p for p in run.unchecked.rglob("*") if p.is_dir()), reverse=True):
            folder.rmdir()
        run.unchecked.rmdir()

    from .report import write_report
    control.emit(None, "report")
    summary.seconds = time.time() - t0
    summary.report_path = str(write_report(docs, summary, settings, priv / "review.html", tick=control.checkpoint))
    (run.out / "README_FIRST.txt").write_text(
        ("for_llm/  -> redacted copies that passed the leak check\n" if settings.verify
           else "for_llm/  -> redacted copies, NOT CHECKED for leaks (--no-verify)\n") +
        ("not_double_checked/  -> redacted copies whose second read you skipped; look at them before sharing\n"
           if run.unchecked.exists() else "") +
        "private/needs_review/  -> copies that did not pass the check; do not share\n"
        "private/  -> NEVER share: vault (token -> real value), review report with originals\n"
        + ("The vault is encrypted; review.html still shows the originals - delete it after reviewing.\n" if passphrase else "")
        + ""
        "Open private/review.html to double-check every redaction before sharing.\n", encoding="utf-8")
    marker.unlink(missing_ok=True)


def _status(res: DocResult) -> str:
    return ("skipped" if res.skipped else "error" if res.error else "held" if res.held
            else "unchecked" if res.unchecked else "done")


def _preview_files(d: Document) -> list[str]:
    return d.preview["outputs"] + [d.preview["text"]] if d.preview else []


def _finish_doc(run: _Run, d: Document, res: DocResult, checker: LeakChecker, vault: Vault, where: str) -> None:
    """The final copy of one document, now that everything is known. Fills in res."""
    settings, progress = run.settings, run.progress
    pv, early = d.preview, _preview_files(d)
    keep = (pv is not None and pv["name"] == d.out_name and pv["sig"] == _signature(d, settings)
            and all(Path(o).exists() for o in early))
    # a copy released earlier (by a previous run or by this run's preview) must not outlive
    # a failed check in this pass
    for old in run.copies(d, d.out_name) + early:
        if str(old) not in run.final and not (keep and str(old) in early):
            _remove(run, res, old)
    if d.error or d.skipped:
        return
    run.control.checkpoint(d.doc_id)
    res.n_findings = len(d.findings)
    res.n_redacted = sum(1 for f in d.findings if f.token and settings.redacts(f.field))
    if keep:
        # the early copy is exactly what this pass would write: only check it with everything now known
        doing = "keeping" if not settings.verify else "double-checking" if pv["unchecked"] else "re-checking"
        progress(f"{where} {doing} {d.doc_id} (unchanged since its early copy)")
        res.outputs, res.text_export = list(pv["outputs"]), pv["text"]
        if settings.verify:
            _verify(run, checker, res, vault)
        _place(run, res, run.unchecked if pv["unchecked"] else run.llm)
        if res.held:
            _report_held(res, progress)
        return
    progress(f"{where} writing" + (" and checking" if settings.verify else "") + f" {d.doc_id}"
             + (" (updated since its early copy)" if pv else ""))
    _write_and_check(run, d, res, checker, vault, reload=True)


def _signature(d: Document, settings: Settings) -> tuple:
    """Everything that decides what the redacted copy looks like."""
    return tuple(sorted((f.page, f.token or "", f.field, bool(settings.redacts(f.field)), f.widget or "",
                         tuple(tuple(round(x, 1) for x in b) for b in f.boxes))
                        for f in d.findings if f.token))


def _report_held(res: DocResult, progress: Callable[[str], None]) -> None:
    progress(f"    ! {res.doc_id} HELD BACK in private/needs_review: "
             + (f"the check could not finish ({res.unverified})" if res.unverified else f"{len(res.leaks)} possible leak(s)"))


def _write_and_check(run: _Run, d: Document, res: DocResult, checker: LeakChecker, vault: Vault,
                     reload: bool, quick: bool = False) -> None:
    """Render d into needs_review, check it, and move it to where it belongs (see _place).
    quick: only the instant text check for now; the pages are read again in the final pass."""
    settings, stage = run.settings, run.stage
    run.control.emit(d.doc_id, "redacting")
    try:
        if reload:
            load_images(d)
        if d.kind == "pdf":
            outs = [render_pdf_doc(d, stage / (d.out_name + ".pdf"), settings)]
        else:
            outs = render_image_doc(d, stage, settings)
        res.outputs = [str(o) for o in outs]
        txt = export_text(d, outs, settings)
        tpath = stage / (d.out_name + ".txt")
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(txt, encoding="utf-8")
        res.text_export = str(tpath)
    except Exception as e:
        log.exception("render failed")
        res.error = f"{type(e).__name__}: {e}"
        run.progress(f"    ! {d.doc_id} could not be redacted: {res.error}")
        return
    finally:
        if reload:
            drop_images(d)
    if settings.verify:
        try:
            _verify(run, checker, res, vault, quick)
        except (RunInterrupt, KeyboardInterrupt):
            for o in res.outputs + [res.text_export]:     # needs_review is for files that failed, not for these
                _remove(run, res, o)
            raise
    _place(run, res, stage)
    if res.held:
        _report_held(res, run.progress)


def _distinct(d: Document) -> list:
    """The findings of a document without repeats of the same value in the same role. Names, tokens
    and parties come out the same, and a large folder has many times fewer of them."""
    if d.distinct is None:
        first: dict = {}
        for f in d.findings:
            first.setdefault((f.field, f.value, f.party, f.ref, f.detector, f.confidence), f)
        d.distinct = list(first.values())
    return d.distinct


def _preview_doc(run: _Run, d: Document, seen: list[Document], prof: list, base_vault: Vault, used_names: set,
                 ocr_cache: dict, line_cache: LineCache, index: int) -> None:
    """Redact and check one freshly read document with what is known so far, and release it to for_llm
    (or, to save it before the slow second read, to not_double_checked).

    Works on copies: the documents' findings and the vault are left untouched for the final pass."""
    settings = run.settings
    saved = [(x, x.findings) for x in seen]
    try:
        for x in seen:      # copies: tokens and completed values must not end up in the originals
            x.findings = [copy.copy(f) for f in (x.findings if x is d else _distinct(x))]
        ents = build_entities([(x.doc_id, f) for x in seen for f in x.findings], settings.extra_terms, prof)
        matcher = Matcher(ents, boilerplate.load())
        for page in d.pages:
            d.findings += matcher.scan_page(page)
        d.findings = dedupe(d.findings, settings)
        fix_remainders(d)
        vault = copy.deepcopy(base_vault)
        assign_tokens(seen, settings, vault)
        checker = LeakChecker(vault, settings)
        checker.ocr_cache, checker.line_cache = ocr_cache, line_cache
        # same naming rule as the final pass (which may still rename it if a later document
        # reveals that the file name holds personal data)
        name = Path(d.doc_id).with_suffix("").as_posix()
        if checker.check_name(name):
            name = f"document_{index:03d}"
        elif name.lower() in used_names:
            name += "_" + Path(d.doc_id).suffix.lstrip(".").lower()
        while name.lower() in used_names:
            name += "_2"
        d.out_name = name
        quick = settings.save_unchecked and settings.verify
        res = DocResult(doc_id=d.doc_id)
        if not quick:
            for old in run.copies(d, name):
                _remove(run, res, old)     # never leave a previous run's copy next to a failed check
        _write_and_check(run, d, res, checker, vault, reload=False, quick=quick)
        if res.held or res.error:
            for o in res.outputs + ([res.text_export] if res.text_export else []):
                _remove(run, res, o)       # the final pass decides about this file
            run.control.emit(d.doc_id, "read")
            return
        used_names.add(name.lower())
        d.preview = {"name": name, "sig": _signature(d, settings), "outputs": res.outputs, "text": res.text_export,
                     "unchecked": res.unchecked}
        run.progress(f"    early copy ready: {run.rel(res.outputs[0])}"
                     + (" (NOT double-checked)" if res.unchecked else "" if settings.verify else " (NOT checked)"))
        run.control.emit(d.doc_id, "early" if not res.unchecked else "saved" if quick else "unchecked", path=res.outputs[0])
    finally:
        for x, fs in saved:
            x.findings = fs


def _verify(run: _Run, checker: LeakChecker, res: DocResult, vault: Vault, quick: bool = False) -> None:
    """Re-read the written files; anything found is redacted again and re-checked.
    Sets res.held, or res.unchecked if pages that should have been read again were not."""
    control = run.control

    def before_page(page: int, pages: int) -> bool:
        control.checkpoint(res.doc_id)
        if quick or res.doc_id in control.skip_check:
            return False
        control.emit(res.doc_id, "checking", page=page + 1, pages=pages)
        return True
    checker.before_page, checker.not_read = before_page, []
    try:
        leaks = _check(checker, res, run.out)
        if leaks:
            run.progress(f"    ! {len(leaks)} possible leak(s) in {res.doc_id}; re-redacting")
            _remediate(res, leaks, vault, run.settings)
            leaks = _check(checker, res, run.out)
        res.leaks = [l.__dict__ for l in leaks]
    except Exception as e:   # one file must not cost the others their check and the report
        log.exception("verification failed")
        res.unverified = type(e).__name__
    res.held = bool(res.leaks or res.unverified)
    # Skipping the second read of a digital page is the same as switching that option off: its text was
    # checked. A picture of text has no other check, so such a file must not enter for_llm.
    res.unchecked = not res.held and (bool(checker.not_read) if quick else any(checker.not_read))


def _check(checker: LeakChecker, res: DocResult, out_dir: Path) -> list[Leak]:
    leaks: list[Leak] = []
    for o in res.outputs:
        p = Path(o)
        label = str(p.relative_to(out_dir))
        leaks += checker.check_pdf(p, label) if p.suffix == ".pdf" else checker.check_image(p, label)
    if res.text_export:
        p = Path(res.text_export)
        leaks += checker.check_textfile(p, str(p.relative_to(out_dir)))
    return leaks


def _remediate(res: DocResult, leaks: list[Leak], vault: Vault, settings: Settings) -> None:
    """Second-pass redaction of anything the checker still found."""
    by_file: dict[str, list[Leak]] = {}
    for l in leaks:
        by_file.setdefault(l.file, []).append(l)
    for o in res.outputs:
        p = Path(o)
        mine = [l for f, ls in by_file.items() if Path(f).name == p.name for l in ls]
        if not mine:
            continue
        if p.suffix == ".pdf":
            doc = pymupdf.open(p)
            for l in mine:
                if l.page < 0:
                    continue
                pg = doc[l.page]
                rects = []
                if l.source == "text":
                    rects = pg.search_for(l.found) or []
                if l.bbox:
                    rects.append(pymupdf.Rect(l.bbox))
                for r in rects:
                    pg.add_redact_annot(r, fill=(0, 0, 0))
                pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
            tmp = p.with_suffix(".tmp.pdf")
            doc.save(tmp, garbage=4, deflate=True, clean=True)
            doc.close()
            tmp.replace(p)
        else:
            img = np.asarray(Image.open(p).convert("RGB"))
            items = [(l.bbox, tok(l.token)) for l in mine if l.bbox]
            if items:
                Image.fromarray(draw_redactions(img, items, settings.style)).save(p)
    if res.text_export:
        p = Path(res.text_export)
        txt = p.read_text(encoding="utf-8")
        for l in leaks:
            if l.source == "text" and not l.found.endswith("(fuzzy)"):
                txt = re.sub(re.escape(l.found), tok(l.token), txt, flags=re.I)
        p.write_text(txt, encoding="utf-8")


def _write_findings(docs: list[Document], path: Path, settings: Settings, include_values: bool = True) -> None:
    rows = []
    for d in docs:
        for f in d.findings:
            rows.append({"doc": d.doc_id, "page": f.page + 1, "field": f.field,
                         "value": f.value if include_values else None,
                         "token": f.token, "redacted": bool(f.token and settings.redacts(f.field)),
                         "detector": f.detector, "confidence": round(f.confidence, 2), "party": f.party,
                         "widget": f.widget, "boxes": [[round(x, 1) for x in b] for b in merge_line_boxes(f.boxes)]})
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


LLM_INSTRUCTIONS = """These documents were redacted locally before sharing. Personal identifiers were replaced by
placeholders written like [[TAXPAYER_SSN]] or [[EMPLOYER_1_NAME]].

Rules for working with them:
1. Treat each placeholder as the real value it stands for. The same placeholder always means the same value
   in every document (e.g. the W-2 for [[TAXPAYER_NAME]] belongs to the same person as [[TAXPAYER_SSN]]).
2. Never guess or invent the hidden values. Copy placeholders exactly, including the double brackets.
3. When you fill out a form or write a document, put the placeholder wherever the real identifier belongs,
   or leave identity boxes (name, SSN, address, bank account) blank. They will be filled in locally afterwards.
4. Amounts, dates, states and all other numbers are real and unredacted.

Placeholders present in these documents:
"""


def _write_llm_helpers(summary: "Summary", vault: Vault, llm_dir: Path, settings: Settings) -> None:
    """One combined text file + instructions listing token NAMES only (no values)."""
    parts = []
    for d in summary.docs:
        if _status(d) == "done" and d.text_export and Path(d.text_export).exists():
            parts.append(Path(d.text_export).read_text(encoding="utf-8"))
    (llm_dir / "_ALL_DOCUMENTS.txt").write_text("\n\n".join(parts), encoding="utf-8")
    used = sorted({t for t, info in vault.tokens.items() if settings.redacts(info.get("field") or "")})
    desc = {"SSN": "social security number", "EIN": "employer ID number", "NAME": "name", "FIRST_NAME": "first name",
            "LAST_NAME": "last name", "ADDRESS": "street address", "CITY": "city", "ZIP": "ZIP code", "APT": "apt/unit",
            "PHONE": "phone", "EMAIL": "e-mail", "ACCOUNT": "account number", "ROUTING": "bank routing number",
            "ID": "identifier", "DOB": "date of birth", "SSN_MASKED": "partially masked SSN"}
    lines = []
    for t in used:
        suf = next((k for k in sorted(desc, key=len, reverse=True) if re.sub(r"_\d+$", "", t).endswith(k)), None)
        lines.append(f"  [[{t}]]" + (f"  - {desc[suf]}" if suf else ""))
    (llm_dir / "_INSTRUCTIONS_FOR_LLM.txt").write_text(LLM_INSTRUCTIONS + "\n".join(lines) + "\n", encoding="utf-8")

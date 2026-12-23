"""Private HTML review report: original pages with every detection outlined,
side by side with the redacted output, plus a findings table."""
from __future__ import annotations

import base64
import html
import io
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from .config import Settings
from .ingest import drop_images, load_images
from .models import Document

COLORS = {"redact": (220, 30, 30), "keep": (20, 150, 60)}


def _b64(img: np.ndarray, max_w: int = 900) -> str:
    im = Image.fromarray(img)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def _overlay(page, findings, settings: Settings) -> np.ndarray:
    im = Image.fromarray(page.image).convert("RGB")
    dr = ImageDraw.Draw(im)
    s = page.img_scale
    for f in findings:
        col = COLORS["redact"] if (f.token and settings.redacts(f.field)) else COLORS["keep"]
        for b in f.boxes:
            dr.rectangle((b[0] * s - 2, b[1] * s - 2, b[2] * s + 2, b[3] * s + 2), outline=col, width=2)
    return np.asarray(im)


def _output_images(outputs: list[str]):
    """Output pages one at a time (a long PDF would not fit in memory at once)."""
    for o in outputs:
        p = Path(o)
        if p.suffix == ".pdf":
            doc = pymupdf.open(p)
            for pg in doc:
                pix = pg.get_pixmap(dpi=100, alpha=False)
                yield np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].copy()
            doc.close()
        else:
            yield np.asarray(Image.open(p).convert("RGB"))


def write_report(docs: list[Document], summary, settings: Settings, path: Path,
                 tick: Callable[[], None] = lambda: None) -> Path:
    """tick is called before each document; it may wait, or raise to stop."""
    part = path.with_suffix(".part")
    try:
        with open(part, "w", encoding="utf-8") as out:
            _write(docs, summary, settings, out, tick)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _write(docs: list[Document], summary, settings: Settings, out, tick: Callable[[], None]) -> None:
    h = []
    h.append("""<!doctype html><html><head><meta charset="utf-8"><title>Redaction review (PRIVATE)</title>
<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222}h1{margin-bottom:4px}
.warn{background:#fff3cd;border:1px solid #e0c060;padding:10px;border-radius:6px}
.bad{background:#fde2e2;border:1px solid #d66;padding:10px;border-radius:6px}
.ok{background:#e3f6e8;border:1px solid #6b6;padding:10px;border-radius:6px}
.pair{display:flex;gap:16px;align-items:flex-start;margin:10px 0 24px}.pair figure{margin:0;flex:1}
.pair img{width:100%;border:1px solid #bbb}figcaption{font-size:12px;color:#555}
table{border-collapse:collapse;font-size:12px;margin:8px 0 20px}td,th{border:1px solid #ccc;padding:3px 6px;text-align:left}
th{background:#f2f2f2}.kept{color:#1a7a3a}.doc{border-top:3px solid #333;margin-top:30px;padding-top:6px}
code{background:#f4f4f4;padding:1px 4px}</style></head><body>""")
    h.append("<h1>Redaction review</h1><p class='warn'><b>PRIVATE:</b> this report shows the ORIGINAL "
             "documents and the vault values. Never share it. Share only the <code>for_llm</code> folder.</p>")
    n_leaks = summary.total_leaks
    errs = [d for d in summary.docs if d.error]
    unver = [d for d in summary.docs if d.unverified]
    held = [d for d in summary.docs if d.held]
    cls = "bad" if (n_leaks or errs or unver) else "ok"
    h.append(f"<p class='{cls}'>{len(summary.docs)} file(s) processed in {summary.seconds:.0f}s - "
             f"{sum(d.n_redacted for d in summary.docs)} identifiers redacted - "
             f"<b>{n_leaks}</b> unresolved possible leak(s) - {len(errs)} error(s) - {len(unver)} file(s) not verified - "
             f"<b>{len(held)}</b> file(s) held back from for_llm - {sum(d.unchecked for d in summary.docs)} not double-checked - "
             f"{sum(d.skipped for d in summary.docs)} skipped.<br>"
             "Red boxes = redacted, green boxes = detected but intentionally kept (e.g. state).</p>")
    res_by_id = {r.doc_id: r for r in summary.docs}
    for d in docs:
        tick()
        out.write("".join(h))   # stream: page pictures of hundreds of files add up to gigabytes
        h.clear()
        r = res_by_id.get(d.doc_id)
        h.append(f"<div class='doc'><h2>{html.escape(d.doc_id)}</h2>")
        if r and r.skipped:
            h.append("<p class='warn'><b>Skipped by you:</b> there is no redacted copy of this file.</p></div>")
            continue
        if d.error or (r and r.error):
            h.append(f"<p class='bad'>Error: {html.escape(d.error or r.error)}</p></div>")
            continue
        if r and r.held:
            h.append("<p class='bad'><b>HELD BACK:</b> this file is in <code>private/needs_review</code>, "
                     "not in <code>for_llm</code>.</p>")
        if r and r.unchecked:
            h.append("<p class='warn'><b>Not double-checked:</b> you skipped the second read, so this file is in "
                     "<code>not_double_checked</code>, not in <code>for_llm</code>. Compare every page below.</p>")
        if r and r.unread:
            h.append("<p class='bad'><b>No text could be read on page " + ", ".join(str(p + 1) for p in r.unread)
                     + ".</b> Nothing was redacted or checked there: look at it before sharing this file.</p>")
        if r and r.leftover:
            h.append("<p class='bad'><b>Outdated copies that were open in another program and are still there:</b> "
                     + ", ".join(f"<code>{html.escape(x)}</code>" for x in r.leftover) + ". Delete them.</p>")
        if d.out_name and d.out_name != Path(d.doc_id).with_suffix("").as_posix():
            h.append(f"<p>Output name: <code>{html.escape(d.out_name)}</code></p>")
        if r and r.unverified:
            h.append(f"<p class='bad'><b>The leak check could not finish for this file "
                     f"({html.escape(r.unverified)}).</b> Check it carefully before sharing.</p>")
        if r and r.leaks:
            h.append("<p class='bad'><b>Possible leaks still present:</b><br>" + "<br>".join(
                html.escape(f"{l['file']} page {l['page'] + 1}: {l['token']} ({l['field']}) found '{l['found']}' via {l['source']}")
                for l in r.leaks) + "</p>")
        outs = _output_images(r.outputs) if r else iter(())
        try:
            load_images(d)
        except Exception as e:
            h.append(f"<p class='bad'>Original pages could not be shown: {html.escape(str(e))}</p>")
        for page in d.pages:
            if page.image is None:
                continue
            fs = [f for f in d.findings if f.page == page.index]
            ov = _overlay(page, fs, settings)
            h.append("<div class='pair'>")
            h.append(f"<figure><img src='data:image/jpeg;base64,{_b64(ov)}'><figcaption>Original page {page.index + 1} "
                     f"({page.kind}{', OCR' if page.ocr_used else ''}) with detections</figcaption></figure>")
            redacted = next(outs, None)
            if redacted is not None:
                h.append(f"<figure><img src='data:image/jpeg;base64,{_b64(redacted)}'>"
                         f"<figcaption>Redacted output</figcaption></figure>")
            h.append("</div>")
        drop_images(d)
        h.append("<table><tr><th>page</th><th>token</th><th>field</th><th>original value</th><th>detector</th><th>conf</th></tr>")
        for f in sorted(d.findings, key=lambda f: (f.page, f.boxes[0][1] if f.boxes else 0)):
            kept = not (f.token and settings.redacts(f.field))
            h.append(f"<tr class='{'kept' if kept else ''}'><td>{f.page + 1}</td><td>{html.escape(f.token or '(kept)')}</td>"
                     f"<td>{f.field}</td><td>{html.escape(f.value)}</td><td>{f.detector}</td><td>{f.confidence:.2f}</td></tr>")
        h.append("</table></div>")
    h.append("</body></html>")
    out.write("".join(h))

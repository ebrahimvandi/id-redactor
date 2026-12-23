"""Debug view: what the detector sees on one file (segments, labels, fields, findings)."""
from __future__ import annotations

import sys
from pathlib import Path

from . import boilerplate
from .config import Settings
from .detect import PageDetector
from .ingest import load_document


def inspect_file(path: str, page_no: int | None = None, show_segments: bool = True) -> None:
    p = Path(path)
    st = Settings()
    doc = load_document(p, p.parent, st)
    if doc.error:
        print("ERROR", doc.error)
        return
    bp = boilerplate.load()
    for page in doc.pages:
        if page_no is not None and page.index != page_no:
            continue
        det = PageDetector(page, bp, st)
        fs = det.run()
        print(f"===== page {page.index} kind={page.kind} words={len(page.words)} segs={len(page.segments)} fields={len(page.fields)}")
        if show_segments:
            for sg in page.segments:
                flags = ("B" if sg.boilerplate else "-") + ("L" if sg.idx in det.label_spans else "-")
                print(f"  seg{sg.idx:<4d} {flags} {tuple(round(x) for x in sg.bbox)} {sg.text[:90]!r}")
        for li in det.labels:
            print(f"  LABEL {li.hit.rule.field}/{li.hit.rule.layout} party={li.party} {li.hit.norm!r} bbox={tuple(round(x) for x in li.bbox)}")
        for f in page.fields:
            if f.value.strip():
                print(f"  FIELD {f.name.split('.')[-1]:12s} {f.value!r:40s} label={f.label[:50]!r}")
        for f in fs:
            print("  FIND", f.short())


if __name__ == "__main__":
    inspect_file(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None,
                 show_segments="--nosegs" not in sys.argv)

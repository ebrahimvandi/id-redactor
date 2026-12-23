"""OCR path smoke test: a scanned W-2 and a phone photo of a bank statement (slow: ~1 min)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymupdf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from synth import bank_statement, fill_form, flatten, make_persona, photo_variant, scan_variant  # noqa: E402

from idredact.config import Settings  # noqa: E402
from idredact.pipeline import redact_folder  # noqa: E402


def test_scan_and_photo(tmp_path):
    p = make_persona(21)
    inp = tmp_path / "in"
    inp.mkdir()
    data, gts = fill_form("fw2", p)
    imgs, _ = scan_variant(flatten(data), gts, 5)
    Image.fromarray(imgs[0]).save(inp / "w2_scan.png")
    data, gts = bank_statement(p)
    imgs, _ = photo_variant(data, gts, 6)
    Image.fromarray(imgs[0]).save(inp / "statement_photo.jpg", quality=88)

    out = tmp_path / "out"
    s = redact_folder(inp, out, Settings(verify=True, verify_ocr=True), progress=lambda m: None)
    assert not [d.error for d in s.docs if d.error]
    assert s.total_leaks == 0

    for txt in (out / "for_llm").glob("*.txt"):
        t = txt.read_text(encoding="utf-8")
        digits = re.sub(r"\D", "", t)
        assert re.sub(r"\D", "", p.ssn) not in digits, txt.name
        assert p.last.upper() not in t.upper(), txt.name
        assert p.street.split()[0] + " " + p.street.split()[1] not in t, txt.name
        assert "[[" in t                                    # tokens present for the LLM

    w2 = (out / "for_llm" / "w2_scan.txt").read_text(encoding="utf-8")
    assert "Wages" in w2 and "Federal income tax withheld" in w2   # form text survives
    fs = json.loads((out / "private" / "findings.json").read_text(encoding="utf-8"))
    kinds = {f["field"] for f in fs if f["doc"] == "w2_scan.png" and f["redacted"]}
    assert {"ssn", "ein", "first_name", "last_name"} <= kinds

    # the LLM hands back the redacted image unchanged -> fill restores the identifiers
    from idredact.fill import fill_folder
    llm = tmp_path / "llm"
    llm.mkdir()
    (llm / "w2_scan.png").write_bytes((out / "for_llm" / "w2_scan.png").read_bytes())
    reps = fill_folder(llm, out / "private", tmp_path / "filled", progress=lambda m: None)
    assert reps[0].tokens_replaced >= 4, reps[0]

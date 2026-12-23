"""Redact -> (simulated LLM work) -> fill round trip on real IRS forms."""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from synth import FORMS, build_corpus, make_persona  # noqa: E402

from idredact.config import Settings  # noqa: E402
from idredact.fill import fill_folder  # noqa: E402
from idredact.pipeline import redact_folder  # noqa: E402

SEED = 11


def _digits(s):
    return re.sub(r"\D", "", s or "")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("rt")
    corpus = base / "corpus"
    build_corpus(corpus, seeds=(SEED,), forms=["f1040", "fw2", "f1099int", "f1040sc", "f1040sb", "fw9"],
                 variants=("fillable", "flat"), freeform=True)
    out = base / "out"
    redact_folder(corpus, out, Settings(verify=False, verify_ocr=False), progress=lambda m: None)
    return {"base": base, "corpus": corpus, "out": out, "p": make_persona(SEED)}


def _blank(form: str, pages=None) -> pymupdf.Document:
    src = pymupdf.open(FORMS / f"{form}.pdf")
    d = pymupdf.open()
    for pg in pages or range(src.page_count):
        d.insert_pdf(src, from_page=pg, to_page=pg)
    return d


def _set(doc, short, value):
    for page in doc:
        for w in page.widgets() or []:
            if w.field_name.split(".")[-1].split("[")[0] == short:
                w.field_value = value
                w.update()
                return
    raise KeyError(short)


def _get(doc, short):
    for page in doc:
        for w in page.widgets() or []:
            if w.field_name.split(".")[-1].split("[")[0] == short:
                return str(w.field_value or "")
    raise KeyError(short)


def test_redaction_outputs_have_no_identifiers(world):
    p = world["p"]
    for f in (world["out"] / "for_llm").glob("*"):
        if f.suffix == ".pdf":
            d = pymupdf.open(f)
            text = "\n".join(pg.get_text() for pg in d)
        elif f.suffix == ".txt":
            text = f.read_text(encoding="utf-8")
        else:
            continue
        for secret in (p.ssn, _digits(p.ssn), p.spouse_ssn, p.street, p.email, p.routing, p.account,
                       f"{p.first} {p.mi}", p.employer.ein, p.employer.name):
            assert secret not in text, f"{secret!r} leaked into {f.name}"
        assert p.last not in text, f"last name leaked into {f.name}"


def test_vault_tokens_are_role_named(world):
    import json
    v = json.loads((world["out"] / "private" / "vault.json").read_text(encoding="utf-8"))["tokens"]
    p = world["p"]
    assert v["TAXPAYER_SSN"]["value"].replace("-", "") == _digits(p.ssn)
    assert v["SPOUSE_SSN"]["value"].replace("-", "") == _digits(p.spouse_ssn)
    assert v["TAXPAYER_FIRST_NAME"]["value"] == f"{p.first} {p.mi}"
    assert v["TAXPAYER_LAST_NAME"]["value"] == p.last
    assert any(k.startswith("EMPLOYER_1_") for k in v)
    assert "DEPENDENT_1_SSN" in v and "DEPENDENT_2_SSN" in v


def test_fill_round_trip(world):
    p, base = world["p"], world["base"]
    llm = base / "llm_out"
    if llm.exists():
        shutil.rmtree(llm)
    llm.mkdir()
    # (a) fresh fillable 1040: LLM filled amounts only, identity left blank
    d = _blank("f1040")
    _set(d, "f1_47", "85,000")
    d.save(llm / "a_1040_blank_identity.pdf")
    # (b) LLM typed tokens into identity fields
    d = _blank("f1040")
    _set(d, "f1_14", "[[TAXPAYER_FIRST_NAME]]")
    _set(d, "f1_15", "[[TAXPAYER_LAST_NAME]]")
    _set(d, "f1_20", "[[TAXPAYER_ADDRESS]]")
    d.save(llm / "b_1040_tokens.pdf")
    # (c) markdown summary with tokens (also an invented-but-derivable token)
    (llm / "c_summary.md").write_text(
        "Return for [[TAXPAYER_FULL_NAME]] (SSN [[TAXPAYER_SSN]]), spouse [[SPOUSE_FIRST_NAME]].\n"
        "Refund to routing [[BANK_ROUTING]].\nUnknown: [[MADE_UP_TOKEN]]\n", encoding="utf-8")
    # (d) the redacted flat 1040 itself
    shutil.copy(world["out"] / "for_llm" / f"s{SEED}_f1040_flat.pdf", llm / "d_redacted_1040.pdf")
    # (e) flattened 1040 with blank identity boxes
    d = _blank("f1040")
    _set(d, "f1_47", "85,000")
    d.bake()
    d.save(llm / "e_1040_flat_blank.pdf")
    # (f) schedule B, schedule C and W-9 with blank identity
    _blank("f1040sb").save(llm / "f_schb.pdf")
    _blank("f1040sc", [0]).save(llm / "f_schc.pdf")
    _blank("fw9", [0]).save(llm / "f_w9.pdf")

    filled = base / "filled"
    reps = {Path(r.file).name: r for r in fill_folder(llm, world["out"] / "private", filled, progress=lambda m: None)}

    a = pymupdf.open(filled / "a_1040_blank_identity.pdf")
    assert _get(a, "f1_14") == f"{p.first} {p.mi}"
    assert _get(a, "f1_15") == p.last
    assert _digits(_get(a, "f1_16")) == _digits(p.ssn)
    assert _get(a, "f1_17") == f"{p.spouse_first} {p.spouse_mi}"
    assert _digits(_get(a, "f1_19")) == _digits(p.spouse_ssn)
    assert _get(a, "f1_20") == p.street
    assert _get(a, "f1_22") == p.city
    assert _get(a, "f1_23") == p.state
    assert _get(a, "f1_24") == p.zip
    assert _get(a, "f1_31") == p.deps[0]["first"]          # dependent 1 first name
    assert _digits(_get(a, "f1_40")) == _digits(p.deps[1]["ssn"])  # dependent 2 SSN
    assert _get(a, "f1_47") == "85,000"                     # LLM's numbers untouched
    assert _digits(_get(a, "f2_37")) == p.routing
    assert _digits(_get(a, "f2_38")) == p.account

    b = pymupdf.open(filled / "b_1040_tokens.pdf")
    assert _get(b, "f1_14") == f"{p.first} {p.mi}" and _get(b, "f1_20") == p.street

    md = (filled / "c_summary.md").read_text(encoding="utf-8")
    assert f"{p.first} {p.mi} {p.last}" in md and p.ssn in md and p.routing in md and p.spouse_first in md
    assert "MADE_UP_TOKEN" in reps["c_summary.md"].unresolved

    dtext = "\n".join(pg.get_text() for pg in pymupdf.open(filled / "d_redacted_1040.pdf"))
    assert p.last in dtext and f"{p.first} {p.mi}" in dtext and "[[" not in dtext

    etext = pymupdf.open(filled / "e_1040_flat_blank.pdf")[0].get_text()
    assert f"{p.first} {p.mi}" in etext and p.last in etext and p.street in etext

    sb = pymupdf.open(filled / "f_schb.pdf")
    assert p.last in _get(sb, "f1_01") and _digits(_get(sb, "f1_02")) == _digits(p.ssn)
    sc = pymupdf.open(filled / "f_schc.pdf")
    assert _get(sc, "f1_1") == f"{p.first} {p.mi} {p.last}" and _digits(_get(sc, "f1_2")) == _digits(p.ssn)
    w9 = pymupdf.open(filled / "f_w9.pdf")
    assert p.last in _get(w9, "f1_01")
    assert _get(w9, "f1_11") + _get(w9, "f1_12") + _get(w9, "f1_13") == _digits(p.ssn)

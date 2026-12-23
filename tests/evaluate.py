"""Measure redaction quality on the synthetic corpus.

    uv run python tests/evaluate.py --seeds 1 2 --variants fillable flat scan photo

Metrics
  * PII recall (box)   - identifier text covered >= 70% by redaction boxes
  * PII recall (text)  - identifier value absent from the LLM-facing text export / PDF text layer
  * over-redaction     - non-identifier items (amounts, descriptions, printed form words) covered > 30%
  * keep violations    - intentionally kept values (state, occupation) that got redacted
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import pymupdf
from shapely.geometry import box as sbox
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from synth import build_corpus  # noqa: E402
from idredact.config import Settings  # noqa: E402
from idredact.pipeline import redact_folder  # noqa: E402
from idredact.textutil import norm_key  # noqa: E402


def coverage(rect, union) -> float:
    r = sbox(*rect)
    if r.area <= 0 or union is None:
        return 0.0
    return r.intersection(union).area / r.area


def present(value: str, text: str, field: str) -> bool:
    if field in ("ssn", "ein", "routing", "account", "phone", "id", "zip"):
        d = re.sub(r"\D", "", value)
        if len(d) < 4:
            return False
        runs = [re.sub(r"\D", "", m.group()) for m in re.finditer(r"\d(?:[ \-.]?\d)*", text)]
        return any(d == r or (len(d) >= 6 and d in r) for r in runs)
    n = norm_key(value)
    if not n:
        return False
    return f" {n} " in f" {norm_key(text)} "


_TEXT_CACHE: dict = {}


def present_any(value: str, text: str) -> bool:
    """Non-identifier value still in the output (exact text, whitespace-insensitive)."""
    v = re.sub(r"\s+", "", value)
    return v in re.sub(r"\s+", "", text)


def evaluate(corpus: Path, out: Path, settings: Settings, quiet=False) -> dict:
    gt_index = json.loads((corpus / "_ground_truth.json").read_text(encoding="utf-8"))
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()
    summary = redact_folder(corpus, out, settings, progress=(lambda m: None) if quiet else print)
    elapsed = time.time() - t0
    findings = json.loads((out / "private" / "findings.json").read_text(encoding="utf-8"))
    boxes = defaultdict(list)
    for f in findings:
        if f["redacted"]:
            for b in f["boxes"]:
                boxes[(f["doc"], f["page"] - 1)].append(b)
    unions = {k: unary_union([sbox(*b) for b in v]) for k, v in boxes.items()}

    stats = defaultdict(lambda: defaultdict(int))
    misses, fps, keepv, textleaks, lost = [], [], [], [], []
    for rel, entry in gt_index.items():
        variant = rel.rsplit("_", 1)[-1].split(".")[0]
        if variant.startswith("p") and variant[1:].isdigit():
            variant = rel.rsplit("_", 2)[-2]
        stem = Path(rel).with_suffix("")
        units = entry["units"] if rel.endswith(".pdf") and ("_flat" in rel or "_fillable" in rel) else "px"
        txt_path = out / "for_llm" / (str(stem) + ".txt")
        out_text = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
        pdf_out = out / "for_llm" / (str(stem) + ".pdf")
        if pdf_out.exists():
            d = pymupdf.open(pdf_out)
            out_text += "\n" + "\n".join(p.get_text() for p in d)
            d.close()
        for g in entry["gt"]:
            if not g["rects"]:
                continue
            u = unions.get((rel, g["page"]))
            cov = min(1.0, sum(coverage(r, u) for r in g["rects"]) / len(g["rects"]))
            s = stats[variant]
            if g["pii"]:
                s["pii"] += 1
                # "City, ST 12345": the state is kept on purpose, so ~70% coverage is complete
                need = 0.55 if g["field"] in ("cityline", "block") else 0.7
                if cov >= need:
                    s["pii_box_hit"] += 1
                else:
                    misses.append((rel, g["field"], g["value"], round(cov, 2)))
                if present(g["value"], out_text, g["field"]):
                    textleaks.append((rel, g["field"], g["value"]))
                else:
                    s["pii_text_ok"] += 1
            elif g["keep"]:
                s["keep"] += 1
                if cov > 0.3:
                    keepv.append((rel, g["field"], g["value"], round(cov, 2)))
                    s["keep_viol"] += 1
            else:
                kind = "printed" if g["field"] == "printed" else "value"
                if kind == "printed" and not re.search(r"\w", g["value"]):
                    continue   # a dash printed between comb boxes carries no information
                s[f"non_{kind}"] += 1
                if cov > 0.3:
                    s[f"fp_{kind}"] += 1
                    fps.append((rel, g["field"], g["value"], round(cov, 2)))
                elif kind == "printed" and units == "pt" and len(g["value"]) >= 5 and not present_any(g["value"], out_text):
                    s["lost_printed"] += 1
                    lost.append((rel, "printed", g["value"]))
                elif kind == "value" and units == "pt" and not present_any(g["value"], out_text):
                    # silently lost (no redaction box, but gone from the output text)
                    s["lost_value"] += 1
                    lost.append((rel, g["field"], g["value"]))
    # every redaction in a PDF must carry a readable token (the LLM needs it; fill needs it)
    tok_missing = []
    for f in findings:
        if not f["redacted"] or not f["doc"].endswith(".pdf"):
            continue
        outp = out / "for_llm" / f["doc"]
        if not outp.exists():
            continue
        key = (f["doc"],)
        if key not in _TEXT_CACHE:
            d = pymupdf.open(outp)
            _TEXT_CACHE[key] = "\n".join(pg.get_text() for pg in d)
            d.close()
        if f"[[{f['token']}]]" not in _TEXT_CACHE[key]:
            tok_missing.append((f["doc"], f["field"], f["token"]))
    _TEXT_CACHE.clear()
    res = {"elapsed": elapsed, "token_missing": sorted(set(tok_missing)), "stats": {k: dict(v) for k, v in stats.items()}, "misses": misses, "fps": fps,
           "keep_violations": keepv, "text_leaks": textleaks, "lost": lost,
           "leaks_after_verify": summary.total_leaks, "errors": [d.error for d in summary.docs if d.error]}
    return res


def print_report(res: dict) -> None:
    print(f"\n=== evaluation ({res['elapsed']:.0f}s) ===")
    print(f"{'variant':10s} {'PII':>5s} {'box-recall':>10s} {'text-recall':>11s} {'values':>7s} {'FP-val':>6s} "
          f"{'printed':>8s} {'FP-prn':>6s} {'keep':>5s} {'kviol':>5s} {'lost':>5s}")
    tot = defaultdict(int)
    for v, s in sorted(res["stats"].items()):
        for k, x in s.items():
            tot[k] += x
        pii = s.get("pii", 0) or 1
        print(f"{v:10s} {s.get('pii', 0):5d} {s.get('pii_box_hit', 0) / pii:10.1%} {s.get('pii_text_ok', 0) / pii:11.1%} "
              f"{s.get('non_value', 0):7d} {s.get('fp_value', 0):6d} {s.get('non_printed', 0):8d} {s.get('fp_printed', 0):6d} "
              f"{s.get('keep', 0):5d} {s.get('keep_viol', 0):5d} {s.get('lost_value', 0) + s.get('lost_printed', 0):5d}")
    pii = tot.get("pii", 0) or 1
    print(f"{'TOTAL':10s} {tot.get('pii', 0):5d} {tot.get('pii_box_hit', 0) / pii:10.1%} {tot.get('pii_text_ok', 0) / pii:11.1%} "
          f"{tot.get('non_value', 0):7d} {tot.get('fp_value', 0):6d} {tot.get('non_printed', 0):8d} {tot.get('fp_printed', 0):6d} "
          f"{tot.get('keep', 0):5d} {tot.get('keep_viol', 0):5d} {tot.get('lost_value', 0) + tot.get('lost_printed', 0):5d}")
    for title, key in (("MISSED identifiers (box coverage < 70%)", "misses"), ("TEXT LEAKS", "text_leaks"),
                       ("OVER-REDACTED (non-identifiers covered > 30%)", "fps"), ("KEEP violations", "keep_violations"),
                       ("LOST non-identifier values (missing from output text)", "lost"),
                       ("REDACTIONS WITHOUT A READABLE TOKEN (PDF)", "token_missing")):
        items = res[key]
        if items:
            print(f"\n{title}: {len(items)}")
            for it in items[:60]:
                print("   ", it)
    print(f"\nleaks remaining after verify: {res['leaks_after_verify']}   errors: {res['errors']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--forms", nargs="*", default=None)
    ap.add_argument("--variants", nargs="+", default=["fillable", "flat", "scan", "photo"])
    ap.add_argument("--no-freeform", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--work", default="tests/_work")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    work = Path(args.work)
    corpus = work / "corpus"
    if corpus.exists():
        shutil.rmtree(corpus)
    build_corpus(corpus, seeds=tuple(args.seeds), forms=args.forms, variants=tuple(args.variants),
                 freeform=not args.no_freeform)
    st = Settings(verify=args.verify, verify_ocr=args.verify)
    res = evaluate(corpus, work / "out", st, quiet=True)
    print_report(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Command line interface.

    idredact redact  <input folder>  -o <output folder>   [options]
    idredact fill    <LLM output folder> --vault <output folder>/private  -o <filled folder>
    idredact gui
    idredact inspect <file>
    idredact learn-blank <blank form PDFs...>
    idredact profile-template -o my_profile.yaml
"""
from __future__ import annotations

import argparse
import getpass
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

PROFILE_TEMPLATE = """# Optional identity profile. Everything here is used ONLY locally to find and redact
# these values even where the forms don't label them, and to fill forms back in.
# Leave out anything you don't want to type - automatic detection still runs.
taxpayer:
  first_name: John Q
  last_name: Smith
  ssn: 123-45-6789
  dob: 01/31/1980
  phone: (555) 123-4567
  email: john.smith@example.com
spouse:
  first_name: Jane R
  last_name: Smith
  ssn: 987-65-4321
dependents:
  - {first_name: Emma, last_name: Smith, ssn: 111-22-3333}
address:
  street: 123 Maple Ave
  apt: 4B
  city: Springfield
  state: IL
  zip: "62704"
bank:
  routing: "011000015"
  account: "123456789012"
employers:
  - Acme Widgets Inc
extra_terms:        # any other strings to always redact (nicknames, business names, ...)
  - Smith Family Trust
never_redact:       # strings that must never be redacted
  - Springfield Clinic
"""


def _passphrase(args, confirm: bool) -> str | None:
    if os.environ.get("IDREDACT_PASSPHRASE"):
        return os.environ["IDREDACT_PASSPHRASE"]
    if not getattr(args, "encrypt", False):
        return None
    p1 = getpass.getpass("Vault passphrase: ")
    if confirm:
        p2 = getpass.getpass("Repeat passphrase: ")
        if p1 != p2:
            sys.exit("passphrases do not match")
    return p1


def cmd_redact(args) -> int:
    from .config import DEFAULT_KEEP, Settings
    from .pipeline import redact_folder
    st = Settings.from_file(args.config)
    if args.keep is not None:
        st.keep_fields = {x.strip() for x in args.keep.split(",") if x.strip()}
    if args.redact_all:
        st.keep_fields = set()
    st.redact_org_names = not args.keep_orgs
    st.verify = not args.no_verify
    st.verify_ocr = st.verify and not args.fast
    st.preview = not args.no_preview
    st.save_unchecked = args.save_unchecked
    st.rasterize_pdf = args.rasterize
    st.style = args.style
    st.ocr_dpi = args.dpi
    st.use_ner = not args.no_ner
    pw = _passphrase(args, confirm=True)
    try:
        s = redact_folder(args.input, args.output, st, profile_path=args.profile, passphrase=pw, resume=not args.restart)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue; pages already read are kept.")
        return 130
    print()
    print(f"Done in {s.seconds:.0f}s. {len(s.docs)} file(s).")
    for d in s.docs:
        status = "skipped" if d.skipped else "ERROR " + d.error if d.error else (f"{d.n_redacted} redacted" + (f", {len(d.leaks)} POSSIBLE LEAK(S)" if d.leaks else "")
                                                        + (f", NOT VERIFIED ({d.unverified})" if d.unverified else ""))
        print(f"  {d.doc_id}: {status}" + (" - HELD BACK in private/needs_review" if d.held else "")
              + (" - NOT DOUBLE-CHECKED, in not_double_checked" if d.unchecked else "")
              + (f" - NO TEXT READ on page {', '.join(str(p + 1) for p in d.unread)}: look at it before sharing" if d.unread else ""))
    print(f"\nShare with the LLM:  {Path(args.output) / 'for_llm'}")
    print(f"Keep private:        {Path(args.output) / 'private'}   (vault + review report)")
    print(f"Review report:       {s.report_path}")
    if not st.verify:
        print("\n!! --no-verify: these files were NOT checked for leaks.")
    if any(d.held for d in s.docs):
        print("\n!! Files that did not pass the leak check were kept out of for_llm - see the review report.")
        return 2
    return 0


def cmd_fill(args) -> int:
    from .fill import fill_folder
    pw = os.environ.get("IDREDACT_PASSPHRASE")
    vault_dir = Path(args.vault)
    if pw is None and (list(vault_dir.glob("*.enc")) or list(vault_dir.glob("private/*.enc"))):
        pw = getpass.getpass("Vault passphrase: ")
    reps = fill_folder(args.input, args.vault, args.output, passphrase=pw)
    print()
    for r in reps:
        if r.error:
            print(f"  {Path(r.file).name}: ERROR {r.error}")
            continue
        print(f"  {Path(r.file).name}: {r.tokens_replaced} token(s) replaced, {len(r.slots_filled)} blank field(s) filled"
              + (f", UNRESOLVED: {', '.join(r.unresolved)}" if r.unresolved else ""))
    print(f"\nFilled files: {args.output}   (details in fill_report.json)")
    return 1 if any(r.unresolved or r.error for r in reps) else 0


def cmd_inspect(args) -> int:
    from .inspect_tool import inspect_file
    inspect_file(args.file, args.page, show_segments=not args.nosegs)
    return 0


def cmd_learn(args) -> int:
    from .boilerplate import learn
    n = learn(args.pdfs)
    print(f"learned {n} new printed-text lines from {len(args.pdfs)} blank form(s)")
    return 0


def cmd_template(args) -> int:
    Path(args.output).write_text(PROFILE_TEMPLATE, encoding="utf-8")
    print(f"wrote {args.output} - edit it, then pass --profile {args.output}")
    return 0


def cmd_gui(args) -> int:
    from .gui import main as gui_main
    gui_main(ask=args.ask)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="idredact", description="Local redaction & re-filling of personal identifiers in tax / financial documents.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("redact", help="redact every PDF / image in a folder")
    r.add_argument("input")
    r.add_argument("-o", "--output", required=True)
    r.add_argument("--profile", help="optional YAML with your known identifiers (see profile-template)")
    r.add_argument("--config", help="optional YAML with settings")
    r.add_argument("--keep", help="comma list of field types to leave visible (default: state,country,occupation)")
    r.add_argument("--redact-all", action="store_true", help="also redact state, country and occupation")
    r.add_argument("--keep-orgs", action="store_true", help="leave employer / payer / bank names visible")
    r.add_argument("--no-verify", action="store_true", help="skip the post-redaction leak check")
    r.add_argument("--fast", action="store_true", help="leak check without OCR (much faster)")
    r.add_argument("--no-preview", action="store_true",
                   help="write files only at the end instead of releasing each one as soon as it is read and checked")
    r.add_argument("--save-unchecked", action="store_true",
                   help="save every file first, in not_double_checked, and double-check them all afterwards")
    r.add_argument("--restart", action="store_true", help="forget what a stopped run has read and start over")
    r.add_argument("--rasterize", action="store_true", help="output image-only PDFs (maximum safety)")
    r.add_argument("--style", choices=["label", "black"], default="label", help="print the token in the box or plain black")
    r.add_argument("--dpi", type=int, default=200, help="OCR resolution for scanned PDFs")
    r.add_argument("--no-ner", action="store_true", help="disable the optional spaCy name recogniser")
    r.add_argument("--encrypt", action="store_true", help="encrypt the vault with a passphrase")
    r.set_defaults(func=cmd_redact)

    f = sub.add_parser("fill", help="put real identifiers back into LLM-produced files")
    f.add_argument("input")
    f.add_argument("--vault", required=True, help="the 'private' folder written by redact (or the output folder)")
    f.add_argument("-o", "--output", required=True)
    f.set_defaults(func=cmd_fill)

    g = sub.add_parser("gui", help="open the desktop window")
    g.add_argument("--ask", action="store_true", help="start by asking which folder or files to work on")
    g.set_defaults(func=cmd_gui)

    i = sub.add_parser("inspect", help="debug: show what the detector sees in one file")
    i.add_argument("file")
    i.add_argument("--page", type=int, default=None)
    i.add_argument("--nosegs", action="store_true")
    i.set_defaults(func=cmd_inspect)

    l = sub.add_parser("learn-blank", help="teach the tool the printed text of your own blank forms")
    l.add_argument("pdfs", nargs="+")
    l.set_defaults(func=cmd_learn)

    t = sub.add_parser("profile-template", help="write an example identity profile")
    t.add_argument("-o", "--output", default="my_profile.yaml")
    t.set_defaults(func=cmd_template)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as e:
        if args.verbose:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

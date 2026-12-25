"""Tests a packed app as a user gets it: hides and restores details (PDF, scan and letter), then opens the window.
    python packaging/smoke_test.py <the program> <folder for results and pictures>"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pymupdf

SSN, NAME = "412-55-6789", "Marguerite Oldfield"


def run(*args) -> None:
    print(">", *args, flush=True)
    subprocess.run([str(a) for a in args], check=True, timeout=600)


def documents(folder: Path) -> None:
    folder.mkdir(parents=True)
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 90), f"Employee's social security number: {SSN}", fontsize=14)
        page.insert_text((72, 130), "Wages, tips, other compensation: 51,234.00", fontsize=14)
        doc.save(folder / "digital.pdf")
        page.get_pixmap(dpi=200).save(folder / "scan.png")
    with pymupdf.open() as doc:         # a name in a sentence is only found by the name recogniser
        doc.new_page().insert_text((72, 90), f"Yesterday I had lunch with {NAME} in the park.", fontsize=12)
        doc.save(folder / "letter.pdf")


def picture(target: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(["screencapture", "-x", str(target)], check=False, timeout=60)
    elif sys.platform.startswith("linux"):
        subprocess.run(["import", "-window", "root", str(target)], check=False, timeout=60)


def window(app: Path, target: Path) -> None:
    p = subprocess.Popen([str(app)])
    try:
        time.sleep(15)
        assert p.poll() is None, f"the window closed by itself: {p.returncode}"
        picture(target)
    finally:
        p.kill()
        p.wait()


def main() -> None:
    app, work = Path(sys.argv[1]).absolute(), Path(sys.argv[2]).absolute()
    documents(work / "in")
    out = work / "out"
    run(app, "redact", work / "in", "-o", out)
    texts = {f.stem: f.read_text(encoding="utf-8") for f in (out / "for_llm").glob("*.txt")}
    for name in ("digital", "scan", "letter"):
        assert SSN not in texts[name] and "Oldfield" not in texts[name] and "[[" in texts[name], (name, texts[name])
    assert "51,234.00" in texts["digital"] and "51,234.00" in texts["scan"]
    if os.name == "posix":
        assert (out / "private").stat().st_mode & 0o077 == 0, "others can read the private folder"
    token = next(k for k, v in json.loads((out / "private" / "vault.json").read_text(encoding="utf-8"))["tokens"].items()
                 if SSN in json.dumps(v))
    (work / "back").mkdir()
    (work / "back" / "answer.txt").write_text(f"SSN: [[{token.strip('[]')}]]", encoding="utf-8")
    run(app, "fill", work / "back", "--vault", out / "private", "-o", work / "filled")
    assert SSN in (work / "filled" / "answer.txt").read_text(encoding="utf-8")

    window(app, work / "window-first-start.png")
    from idredact import gui
    gui._terms_file().parent.mkdir(parents=True, exist_ok=True)
    gui._terms_file().write_text(gui._terms_id(), encoding="utf-8")
    window(app, work / "window.png")
    print("The packed app works.")


if __name__ == "__main__":
    main()

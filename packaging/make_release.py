"""Collects the license texts of everything in the standalone app and zips it for a GitHub release.
Run after build_standalone.bat:  build\\venv\\Scripts\\python.exe packaging\\make_release.py"""
import hashlib
import sys
import tomllib
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).parent.parent
APP = ROOT / "dist" / "ID Redactor"
URL = "https://github.com/ebrahimvandi/id-redactor"
NAMES = ("licen", "copying", "notice")
BUILD_ONLY = {"idredact", "altgraph", "pefile", "pywin32-ctypes", "pyinstaller-hooks-contrib"}


def third_party() -> str:
    parts = ["Third-party software in ID Redactor\n\nID Redactor itself is licensed under the GNU AGPL v3 (see LICENSE.txt).\n"
             "PyMuPDF and MuPDF (Artifex Software, Inc.) are used under the GNU AGPL v3, the same text as LICENSE.txt.\n"
             "The PyInstaller start program is under the GPL with an exception that allows any use.\n"]
    for d in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = d.metadata["Name"]
        if name.lower().replace("_", "-") in BUILD_ONLY:
            continue
        files = [Path(d.locate_file(f)) for f in d.files or [] if any(n in f.name.lower() for n in NAMES)
                 and f.suffix.lower() in ("", ".txt", ".md", ".rst", ".apache", ".bsd", ".python")]
        kind = d.metadata.get("License-Expression") or (d.metadata.get("License") or "").split("\n")[0][:100]
        parts.append(f"\n{'=' * 90}\n{name} {d.version}   {kind}\n{d.metadata.get('Home-page') or ''}\n{'=' * 90}\n")
        parts += [f.read_text(encoding="utf-8", errors="replace") for f in dict.fromkeys(files) if f.is_file()]
    py = Path(sys.base_prefix) / "LICENSE.txt"
    parts.append(f"\n{'=' * 90}\nPython {sys.version.split()[0]}\n{'=' * 90}\n{py.read_text(encoding='utf-8', errors='replace')}")
    return "\n".join(parts)


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    extra = {
        "LICENSE.txt": (ROOT / "LICENSE").read_text(encoding="utf-8"),
        "DISCLAIMER.txt": (ROOT / "src" / "idredact" / "data" / "disclaimer.txt").read_text(encoding="utf-8"),
        "THIRD_PARTY_LICENSES.txt": third_party(),
        "READ ME FIRST.txt": f"""ID Redactor {version}

1. Keep this whole folder together. The app does not work without the "_internal" folder.
2. Double-click "ID Redactor.exe". If Windows says "Windows protected your PC", choose
   "More info", then "Run anyway". (The app is not signed with a paid certificate.)
3. Choose your documents and press Start.
4. LOOK AT EVERY PAGE in the "for_llm" folder before you share it. No tool finds everything.
5. Never share the "private" folder. It contains your real details.

Instructions with pictures, and the source code (GNU AGPL v3):
{URL}

This program comes with ABSOLUTELY NO WARRANTY, and the author accepts no liability, to the extent the
law permits. See DISCLAIMER.txt and LICENSE.txt.
""",
    }
    target = ROOT / "dist" / "ID-Redactor-Windows.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(APP.rglob("*")):
            if f.is_file():
                z.write(f, Path("ID Redactor") / f.relative_to(APP))
        for name, text in extra.items():
            z.writestr(f"ID Redactor/{name}", text.replace("\n", "\r\n").encode("utf-8"))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (ROOT / "dist" / "ID-Redactor-Windows.zip.sha256").write_text(f"{digest}  {target.name}\n", newline="\n")
    print(target, f"{target.stat().st_size / 1e6:.0f} MB", digest)


if __name__ == "__main__":
    main()

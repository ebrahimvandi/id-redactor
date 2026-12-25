"""Collects the license texts of everything in the standalone app and packs it for a GitHub release.
Run after build_standalone.bat:  build\\venv\\Scripts\\python.exe packaging\\make_release.py
or after build_standalone.sh:    build/venv/bin/python packaging/make_release.py"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).parent.parent
APP = ROOT / "dist" / "ID Redactor"
MAC_APP = ROOT / "dist" / "ID Redactor.app"
URL = "https://github.com/ebrahimvandi/id-redactor"
NAMES = ("licen", "copying", "notice")
BUILD_ONLY = {"idredact", "altgraph", "macholib", "pefile", "pywin32-ctypes", "pyinstaller-hooks-contrib"}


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
    py = next(p for p in (Path(sys.base_prefix) / "LICENSE.txt",
                          Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt")
              if p.is_file())
    parts.append(f"\n{'=' * 90}\nPython {sys.version.split()[0]}\n{'=' * 90}\n{py.read_text(encoding='utf-8', errors='replace')}")
    return "\n".join(parts)


START = {
    "win32": """1. Keep this whole folder together. The app does not work without the "_internal" folder.
2. Double-click "ID Redactor.exe". If Windows says "Windows protected your PC", choose
   "More info", then "Run anyway". (The app is not signed with a paid certificate.)""",
    "darwin": """1. For Macs with an Apple chip (M1 or newer) and macOS 15 or newer. You can drag "ID Redactor" to Applications.
2. Double-click "ID Redactor". The first time, macOS says it could not verify the app. Click "Done", open
   System Settings > Privacy & Security, scroll down and click "Open Anyway".
   (The app is not signed with a paid certificate.)""",
    "linux": """1. Keep this whole folder together. The app does not work without the "_internal" folder.
2. Double-click "ID Redactor", or right-click it and choose "Run as a Program". If your file manager
   does not start programs, open a terminal in this folder and type:  ./"ID Redactor\"""",
}


def pack(extra: dict[str, str]) -> Path:
    """One download with one folder in it: the app and the texts."""
    if sys.platform == "win32":
        target = ROOT / "dist" / "ID-Redactor-Windows.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(APP.rglob("*")):
                if f.is_file():
                    z.write(f, Path("ID Redactor") / f.relative_to(APP))
            for name, text in extra.items():
                z.writestr(f"ID Redactor/{name}", text.replace("\n", "\r\n").encode("utf-8"))
        return target
    # the others have links and "may be run" marks, which must survive the packing
    folder = ROOT / "build" / "release" / "ID Redactor"
    shutil.rmtree(folder, ignore_errors=True)
    if sys.platform == "darwin":
        shutil.copytree(MAC_APP, folder / MAC_APP.name, symlinks=True)     # texts go next to it: adding to it breaks its signature
    else:
        shutil.copytree(APP, folder, symlinks=True)
    for name, text in extra.items():
        (folder / name).write_text(text, encoding="utf-8")
    if sys.platform == "darwin":
        target = ROOT / "dist" / "ID-Redactor-Mac.zip"
        target.unlink(missing_ok=True)
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(folder), str(target)], check=True)
    else:
        target = ROOT / "dist" / "ID-Redactor-Linux.tar.gz"
        with tarfile.open(target, "w:gz", compresslevel=6) as t:
            t.add(folder, folder.name, filter=lambda i: i.replace(uid=0, gid=0, uname="", gname=""))
    return target


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    extra = {
        "LICENSE.txt": (ROOT / "LICENSE").read_text(encoding="utf-8"),
        "DISCLAIMER.txt": (ROOT / "src" / "idredact" / "data" / "disclaimer.txt").read_text(encoding="utf-8"),
        "THIRD_PARTY_LICENSES.txt": third_party(),
        "READ ME FIRST.txt": f"""ID Redactor {version}

{START[sys.platform]}
3. Choose your documents and press Start.
4. LOOK AT EVERY PAGE in the "for_llm" folder before you share it. No tool finds everything.
5. Never share the "private" folder. It contains your real details.

Instructions with pictures, and the source code (GNU AGPL v3):
{URL}

This program comes with ABSOLUTELY NO WARRANTY, and the author accepts no liability, to the extent the
law permits. See DISCLAIMER.txt and LICENSE.txt.
""",
    }
    target = pack(extra)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (ROOT / "dist" / f"{target.name}.sha256").write_text(f"{digest}  {target.name}\n", newline="\n")
    print(target, f"{target.stat().st_size / 1e6:.0f} MB", digest)


if __name__ == "__main__":
    main()

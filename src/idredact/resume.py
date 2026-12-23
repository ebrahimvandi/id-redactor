"""What a run has read so far, so that a stopped (or crashed) run can continue where it was.

Reading a page with OCR takes ~10 s; everything else is quick. So only the OCR results are kept,
one small file per page, found again by the page's pixels. A resumed run simply starts over and
gets every page it already read back at once, also in the middle of a long document. If a source
file has changed, its pixels have too, and it is read again.

The folder holds text of the original documents. It lives in private/, is encrypted when the
vault is, and is deleted when the run is complete."""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

from .store import _fernet

log = logging.getLogger(__name__)

FOLDER = "progress"
INFO = "info.json"


def read_info(out_dir: str | Path) -> Optional[dict]:
    """Facts about an unfinished run in this output folder, or None.
    {"total": files, "read": files read, "skip": [...], "skip_check": [...], "salt": only if encrypted}"""
    try:
        info = json.loads((Path(out_dir) / "private" / FOLDER / INFO).read_text(encoding="utf-8"))
        return info if isinstance(info, dict) else None
    except (OSError, ValueError):
        return None


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)      # never a half-written file, even if the computer is switched off


class Progress:
    def __init__(self, out_dir: Path, passphrase: Optional[str] = None, fresh: bool = False):
        self.dir = Path(out_dir) / "private" / FOLDER
        if fresh:
            self.clear()
        self.info = read_info(out_dir) or {}
        self._box = None
        salt = self.info.get("salt")
        if salt and not passphrase:
            raise ValueError("the unfinished run in this output folder is protected by a passphrase: "
                             "enter it to resume, or start over")
        self.dir.mkdir(parents=True, exist_ok=True)
        if passphrase:
            raw = base64.b64decode(salt) if salt else os.urandom(16)
            self._box = _fernet(passphrase, raw)
            if salt:
                from cryptography.fernet import InvalidToken
                try:
                    self._box.decrypt(self.info["check"].encode())
                except InvalidToken:
                    raise ValueError("wrong passphrase for the unfinished run in this output folder: "
                                     "enter the right one to resume, or start over") from None
            else:       # begun without a passphrase: protect what is already there
                for p in self.dir.glob("*.page"):
                    _write(p, self._box.encrypt(p.read_bytes()))
                self.info.update(salt=base64.b64encode(raw).decode(), check=self._box.encrypt(b"ok").decode())
        self.update()

    def update(self, **facts) -> None:
        self.info.update(facts)
        try:
            _write(self.dir / INFO, json.dumps(self.info).encode("utf-8"))
        except OSError as e:
            log.warning("progress could not be saved: %s", e)

    # ---- pages, used by ocr.ocr_image
    def get(self, key: str) -> Optional[list]:
        try:
            data = (self.dir / f"{key}.page").read_bytes()
            return json.loads(self._box.decrypt(data) if self._box else data)
        except FileNotFoundError:
            return None
        except Exception as e:      # damaged: read the page again
            log.warning("saved page ignored: %s", type(e).__name__)
            return None

    def put(self, key: str, lines: list) -> None:
        data = json.dumps(lines, ensure_ascii=False).encode("utf-8")
        try:
            _write(self.dir / f"{key}.page", self._box.encrypt(data) if self._box else data)
        except OSError as e:        # e.g. disk full: the run itself can go on
            log.warning("progress could not be saved: %s", e)

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

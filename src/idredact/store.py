"""Vault persistence (optionally encrypted with a passphrase) and identity profiles."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Optional

import yaml

from .models import Finding
from .resolve import Vault

VAULT_PLAIN = "vault.json"
VAULT_ENC = "vault.json.enc"


def _fernet(passphrase: str, salt: bytes):
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    key = Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1).derive(passphrase.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key))


def save_vault(vault: Vault, private_dir: Path, passphrase: Optional[str] = None) -> Path:
    private_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(vault.to_json(), indent=2, ensure_ascii=False).encode("utf-8")
    if passphrase:
        salt = os.urandom(16)
        blob = salt + _fernet(passphrase, salt).encrypt(data)
        path = private_dir / VAULT_ENC
        path.write_bytes(blob)
        plain = private_dir / VAULT_PLAIN
        if plain.exists():
            plain.unlink()
        return path
    path = private_dir / VAULT_PLAIN
    path.write_bytes(data)
    return path


def find_vault(location: Path) -> Optional[Path]:
    location = Path(location)
    if location.is_file():
        return location
    for cand in (location / VAULT_ENC, location / VAULT_PLAIN,
                 location / "private" / VAULT_ENC, location / "private" / VAULT_PLAIN):
        if cand.exists():
            return cand
    return None


def load_vault(location: Path, passphrase: Optional[str] = None) -> Vault:
    path = find_vault(location)
    if path is None:
        raise FileNotFoundError(f"no vault found at {location}")
    raw = path.read_bytes()
    if path.name.endswith(".enc"):
        if not passphrase:
            raise ValueError("this vault is encrypted - a passphrase is required")
        from cryptography.fernet import InvalidToken
        try:
            raw = _fernet(passphrase, raw[:16]).decrypt(raw[16:])
        except InvalidToken:
            raise ValueError("wrong passphrase for the vault") from None
    return Vault.from_json(json.loads(raw.decode("utf-8")))


# --------------------------------------------------------------------------- profiles
PROFILE_FIELDS = {
    "first_name": "first_name", "last_name": "last_name", "name": "name", "full_name": "name",
    "ssn": "ssn", "itin": "ssn", "dob": "dob", "date_of_birth": "dob", "phone": "phone", "email": "email",
    "occupation": "occupation", "ip_pin": "id", "street": "street", "address": "street", "apt": "apt",
    "city": "city", "state": "state", "zip": "zip", "country": "country", "routing": "routing",
    "account": "account", "ein": "ein",
}


def profile_findings(path: Optional[str]) -> tuple[list[Finding], list[str], list[str]]:
    """Read a user-supplied identity profile (YAML) -> (findings, extra_terms, never_redact)."""
    if not path:
        return [], [], []
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: list[Finding] = []

    def add_party(party: str, d: dict):
        for k, v in (d or {}).items():
            fld = PROFILE_FIELDS.get(k)
            if fld and v not in (None, ""):
                out.append(Finding(field=fld, value=str(v), page=-1, boxes=[], detector="profile",
                                   confidence=1.0, party=party))

    add_party("taxpayer", data.get("taxpayer"))
    add_party("spouse", data.get("spouse"))
    for i, dep in enumerate(data.get("dependents") or [], start=1):
        add_party(f"dependent_{i}", dep)
    add_party("taxpayer", data.get("address"))
    add_party("bank", data.get("bank"))
    for i, emp in enumerate(data.get("employers") or [], start=1):
        add_party("employer", emp if isinstance(emp, dict) else {"name": emp})
    for f in out:
        if f.party == "employer" and f.field == "name":
            f.field = "org_name"
    return out, list(data.get("extra_terms") or []), list(data.get("never_redact") or [])


ROLE_FIELDS = ["first_name", "last_name", "name", "ssn", "dob", "phone", "email", "street", "apt", "city",
               "state", "zip", "country", "routing", "account", "id", "ein", "occupation"]


def build_profile(vault: Vault, state_values: dict) -> dict:
    """Structured identity derived from the vault: {PARTY: {field: value}} for the fill step."""
    prof: dict = {}
    for tok, info in vault.tokens.items():
        party, fld = info.get("party"), info.get("field")
        if not party or not fld:
            continue
        slot = prof.setdefault(party, {})
        slot.setdefault(fld, info.get("value"))
        slot.setdefault("_tokens", {}).setdefault(fld, tok)
    for party, vals in state_values.items():
        for fld, v in vals.items():
            prof.setdefault(party, {}).setdefault(fld, v)
    return prof

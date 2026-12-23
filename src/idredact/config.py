"""Redaction policy and tunables."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Semantic field types the detectors can emit.
FIELD_TYPES = {
    "name":        "Person full name",
    "first_name":  "Person first name (+ middle initial)",
    "last_name":   "Person last name",
    "org_name":    "Business / employer / payer name",
    "ssn":         "Social security number, ITIN or other personal TIN (incl. masked forms)",
    "ein":         "Employer identification number / business TIN",
    "street":      "Street address line / P.O. box",
    "apt":         "Apartment / unit / suite",
    "city":        "City / town",
    "state":       "State / province",
    "zip":         "ZIP / postal code",
    "country":     "Country",
    "address":     "Other address line",
    "phone":       "Telephone number",
    "email":       "E-mail address",
    "account":     "Bank / brokerage / customer account number",
    "routing":     "Bank routing number",
    "card":        "Payment card number",
    "dob":         "Date of birth",
    "id":          "Other identifier (IP PIN, PTIN, control no., state ID, member ID, license no.)",
    "signature":   "Handwritten signature region",
    "occupation":  "Occupation",
}

# Fields kept visible by default: they matter for tax math and identify very little.
DEFAULT_KEEP = {"state", "country", "occupation"}

# Grouping used for entity identity (values in the same group with the same
# normalized text are the same entity and share one token).
FIELD_GROUP = {
    "name": "name", "first_name": "name", "last_name": "name", "org_name": "name",
    "ssn": "num", "ein": "num", "routing": "num", "account": "num", "card": "num",
    "phone": "num", "id": "id", "zip": "zip",
    "street": "addr", "apt": "addr", "city": "addr", "address": "addr",
    "state": "state", "country": "country",
    "email": "email", "dob": "dob", "signature": "sig", "occupation": "occ",
}

# Suffix used when building token names, e.g. TAXPAYER_SSN, EMPLOYER_1_NAME
TOKEN_SUFFIX = {
    "name": "NAME", "first_name": "FIRST_NAME", "last_name": "LAST_NAME", "org_name": "NAME",
    "ssn": "SSN", "ein": "EIN", "street": "ADDRESS", "apt": "APT", "city": "CITY",
    "state": "STATE", "zip": "ZIP", "country": "COUNTRY", "address": "ADDRESS_LINE",
    "phone": "PHONE", "email": "EMAIL", "account": "ACCOUNT", "routing": "ROUTING",
    "card": "CARD", "dob": "DOB", "id": "ID", "signature": "SIGNATURE", "occupation": "OCCUPATION",
}

# Government / toll-free numbers and addresses that appear in form instructions.
TOLL_FREE_PREFIXES = ("800", "888", "877", "866", "855", "844", "833", "822")
ALLOW_EMAIL_DOMAINS = (".gov", "irs.gov", "ssa.gov")
IRS_CITY_ZIPS = {  # service-center addresses printed on forms/instructions
    ("austin", "73301"), ("kansas city", "64999"), ("ogden", "84201"), ("fresno", "93888"),
    ("charlotte", "28201"), ("louisville", "40293"), ("cincinnati", "45999"),
    ("covington", "41011"), ("memphis", "37501"), ("philadelphia", "19255"),
    ("andover", "05501"), ("atlanta", "39901"), ("chamblee", "30341"),
    ("washington", "20224"), ("hartford", "06176"), ("st. louis", "63197"),
}


@dataclass
class Settings:
    keep_fields: set = field(default_factory=lambda: set(DEFAULT_KEEP))
    ocr_dpi: int = 200                 # render DPI for scanned PDF pages
    verify: bool = True                # post-redaction leak check
    verify_ocr: bool = True            # OCR the outputs during verification
    preview: bool = True               # release each file as soon as it is read and checked; final pass updates it
    save_unchecked: bool = False       # instead: save every file first (not_double_checked), double-check them all after
    rasterize_pdf: bool = False        # output image-only PDFs (maximum safety)
    style: str = "label"               # "label" (token printed in box) | "black"
    use_ner: bool = True               # use spaCy NER for prose (if installed)
    redact_org_names: bool = True      # employer / payer / bank names
    extra_terms: list = field(default_factory=list)   # always redact these strings
    never_redact: list = field(default_factory=list)  # never redact these strings
    workers: int = 1

    def redacts(self, field_type: str) -> bool:
        if field_type == "org_name" and not self.redact_org_names:
            return False
        return field_type not in self.keep_fields

    @classmethod
    def from_file(cls, path: Optional[str]) -> "Settings":
        s = cls()
        if not path:
            return s
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for k, v in data.items():
            if k == "keep_fields":
                s.keep_fields = set(v)
            elif hasattr(s, k):
                setattr(s, k, v)
        return s

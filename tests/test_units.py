"""Fast unit tests for the detection building blocks."""
from __future__ import annotations

from idredact.boilerplate import load as load_bp
from idredact.fill import Resolver, TOKEN_RX
from idredact.forms import find_labels
from idredact.patterns import aba_ok, luhn_ok, scan, scan_address, validate
from idredact.resolve import Vault, norm_value


def fields(text):
    return sorted({(f, text[s:e]) for f, s, e, _ in scan(text)})


# ----------------------------------------------------------------- patterns
def test_ssn_formats():
    assert ("ssn", "123-45-6789") in fields("SSN 123-45-6789")
    assert ("ssn", "123 45 6789") in fields("social security no. 123 45 6789")
    assert ("ssn", "XXX-XX-6789") in fields("SSN: XXX-XX-6789")
    assert ("ssn", "***-**-6789") in fields("ID ***-**-6789")
    assert ("ssn", "123456789") in fields("SSN 123456789")


def test_ssn_rejections():
    assert fields("000-12-3456") == []          # invalid area
    assert fields("666-12-3456") == []
    assert fields("123-00-4567") == []          # invalid group
    assert fields("Wages 123456789") == []      # bare 9 digits need context
    assert fields("total 52,340.17") == []


def test_itin_and_ein():
    assert ("ssn", "912-78-1234") in fields("ITIN 912-78-1234")
    assert ("ein", "12-3456789") in fields("EIN 12-3456789")
    assert ("ein", "00-1234567") not in fields("00-1234567")   # invalid prefix


def test_phone_and_toll_free():
    assert ("phone", "(217) 555-0148") in fields("Call (217) 555-0148 today")
    assert fields("IRS help line 1-800-829-1040") == []     # government toll-free is not personal


def test_email_and_gov_allowlist():
    assert ("email", "jane.doe@example.com") in fields("mail jane.doe@example.com")
    assert fields("see forms@irs.gov") == []


def test_checksums():
    assert aba_ok("011000015") and not aba_ok("011000016")
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert ("routing", "011000015") in fields("Routing number 011000015")
    assert ("card", "4111 1111 1111 1111") in fields("card 4111 1111 1111 1111")


def test_context_values():
    assert ("account", "4498157012") in fields("Account Number: 4498157012")
    assert ("account", "****6534") in fields("Direct Deposit: ****6534")
    assert ("dob", "01/31/1980") in fields("Date of birth: 01/31/1980")
    assert ("id", "E10432") in fields("Employee ID: E10432")
    assert not any(f == "account" for f, _ in fields("Account balance $1,234.56"))


def test_addresses():
    hits = {(f, "123 Maple Ave Apt 4B Springfield, IL 62704"[s:e]) for f, s, e, _ in
            scan_address("123 Maple Ave Apt 4B Springfield, IL 62704")}
    assert ("street", "123 Maple Ave Apt 4B") in hits
    assert ("zip", "62704") in hits and ("state", "IL") in hits
    assert any(f == "street" for f, *_ in scan_address("P.O. Box 1234"))
    assert scan_address("1 Wages, tips, other compensation") == []
    # OCR dropped spaces
    assert any(f == "street" for f, *_ in scan_address("6561Ashford Way"))
    hits = {(f, "Madison, WI53703"[s:e]) for f, s, e, _ in scan_address("Madison, WI53703")}
    assert ("zip", "53703") in hits and ("city", "Madison") in hits


def test_validators():
    assert validate("ssn", "1 2 3 4 5 6 7 8 9")          # comb boxes
    assert validate("name", "JOHN Q SMITH") and not validate("name", "52,340.00")
    assert validate("street", "100 Industrial Way") and not validate("street", "Wages")
    assert not validate("address", "175")                # bare number is not an address
    assert validate("account", "NEC-4867") and not validate("account", "$1,204.00")


# ----------------------------------------------------------------- labels
def labels(text):
    return [(h.rule.field, h.norm) for h in find_labels(text)]


def test_label_rules():
    assert labels("Your first name and middle initial")[0][0] == "first_name"
    assert labels("a Employee's social security number")[0][0] == "ssn"
    assert labels("c Employer’s name, address, and ZIP code")[0][0] == "block"
    assert labels("PAYER'S TIN")[0][0] == "ein"
    assert labels("Name(s) shown on return")[0][0] == "name"
    assert labels("Account number (see instructions)")[0][0] == "account"
    assert ("id", "employers state id number") in labels("15 State Employer's state ID number")
    assert labels("Name: John Smith")[0][0] == "name"


def test_label_rejections():
    assert labels("Name of payer") == []                          # "Name" only as a whole label
    assert labels("Enter your social security number below") == []  # prose, not a label
    assert labels("16 State wages, tips, etc.") == []


# ----------------------------------------------------------------- boilerplate
def test_boilerplate_guard():
    bp = load_bp()
    assert bp.contains("Your first name and middle initial")
    assert bp.contains("Wages, tips, other compensation")
    assert not bp.contains("John Q")
    assert not bp.contains("100 Industrial Way")
    assert not bp.contains("5 2 3")            # digits are not boilerplate by bigram statistics


# ----------------------------------------------------------------- tokens & fill resolver
def test_entity_normalisation():
    assert norm_value("ssn", "123-45-6789") == norm_value("ssn", "123 45 6789") == "123456789"
    assert norm_value("phone", "+1 (217) 555-0148") == "2175550148"
    assert norm_value("name", "Smith,  John") == norm_value("name", "SMITH JOHN")


def test_resolver_tokens_and_derived():
    v = Vault()
    v.tokens = {"TAXPAYER_SSN": {"value": "123-45-6789"}, "TAXPAYER_FIRST_NAME": {"value": "John Q"},
                "TAXPAYER_LAST_NAME": {"value": "Smith"}}
    prof = {"TAXPAYER": {"first_name": "John Q", "last_name": "Smith", "ssn": "123-45-6789", "city": "Springfield",
                         "state": "IL", "zip": "62704"},
            "SPOUSE": {"first_name": "Jane R", "last_name": "Smith"}}
    R = Resolver(v, prof)
    out, n, unres = R.replace_text("For [[TAXPAYER_FULL_NAME]] ({{TAXPAYER_SSN}}) and <<SPOUSE_FIRST_NAME>>, "
                                   "[[TAXPAYER_CITY_STATE_ZIP]], [[NOPE_TOKEN]]")
    assert out.startswith("For John Q Smith (123-45-6789) and Jane R, Springfield, IL 62704")
    assert unres == ["NOPE_TOKEN"]
    assert R.names_on_return() == "John Q & Jane R Smith"
    assert R.slot("ssn", "preparer") is None          # never fill other parties
    assert R.slot("zip", "taxpayer", "foreign postal code") is None


def test_token_regex_variants():
    found = [next(g for g in m.groups() if g) for m in TOKEN_RX.finditer(
        "[[A_B]] [C_D] {{E_F}} <<G_H>> I_J plain WORD")]
    assert found == ["A_B", "C_D", "E_F", "G_H", "I_J"]

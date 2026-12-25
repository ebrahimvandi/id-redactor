"""Filling real values into files that came from outside (an AI's answer, a download).

Such a file may have been prepared, for example by hidden instructions in a document the AI read, so
that a real value ends up where merely opening the file sends it away: in a web address, a formula,
a script. So values are never written into such places, and files that can fetch or send
things by themselves are made harmless or are not filled at all."""
from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

MAX_UNPACKED = 500_000_000      # a small Office file can unpack to fill the memory

# functions that reach out of the sheet, and the old "program|topic!item" links
_NETWORK = re.compile(r"\b(WEBSERVICE|HYPERLINK|IMAGE|RTD|CALL|REGISTER(?:\.ID)?|SQL\.REQUEST|DDE|PY|COPILOT|"
                      r"IMPORT(?:DATA|XML|HTML|FEED|RANGE))\s*\(", re.I)
_DDE = re.compile(r"[=+\-@][^|\n]{0,200}\|[^!\n]{0,500}!")
_WORD_FIELD = re.compile(r"INCLUDE(?:PICTURE|TEXT)|DDE(?:AUTO)?\s|IMPORT\s|(?<!HYPER)LINK\s|DATABASE\s|MACROBUTTON", re.I)
_URL_BEFORE = re.compile(r"(?:://|(?<![:\w/])//\w|\\\\[\w.\-]+[\\/]|\bwww\.|\bmailto:)[^\s\"'<>]*$|<[a-z][a-z0-9+.\-]*:[^<>\n]*$", re.I)
_TAG = re.compile(r"""<[A-Za-z/!?](?:"[^"]*"|'[^']*'|[^'">])*>""")
_VALUE_ATTR = re.compile(r"""\bvalue\s*=\s*(?:"[^"]*|'[^']*|[^\s"'>]*)$""", re.I)
_CSP = ('<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; img-src data:; font-src data:; form-action 'none'; base-uri 'none'\">\n")


class UnsafeFile(ValueError):
    """The file could send the real values somewhere, so nothing was filled in."""

    def __init__(self, what: str):
        super().__init__(f"not filled for your safety: this file contains {what}, which could send your details to someone "
                         "else when it is opened. Ask the AI for a plain version")


def blocked_spans(text: str, tokens: list[tuple[int, int]], markup: bool) -> set[int]:
    """Starts of the tokens that stand in a web address or inside an HTML tag (other than value="...")."""
    out, masked = set(), text
    for a, b in tokens:         # a token before this one may itself contain < or >
        masked = masked[:a] + "T" * (b - a) + masked[b:]
    for a, _ in tokens:
        if _URL_BEFORE.search(masked, max(0, a - 4000), a):
            out.add(a)
    if markup and tokens:
        spans = [(m.start(), m.end()) for m in _TAG.finditer(masked)]
        for a, b in tokens:
            for s, e in spans:
                if s < a and b < e and not _VALUE_ATTR.search(masked, s, a):
                    out.add(a)
    return out


def check_text(text: str, ext: str) -> None:
    if ext in (".csv", ".tsv") and (_NETWORK.search(text) or re.search(r"(?m)(?:^|[,;\t\"])\s*" + _DDE.pattern, text)):
        raise UnsafeFile("a formula that connects to the internet or another program")
    if ext == ".rtf" and re.search(r"\\obj|\\\*\\template|" + _WORD_FIELD.pattern, text, re.I):
        raise UnsafeFile("an embedded object or a link to other content")
    if ext == ".xml" and re.search(r"<!DOCTYPE|<!ENTITY|<\?xml-stylesheet|1999/xhtml|2000/svg|<(?:\w+:)?script", text, re.I):
        raise UnsafeFile("active content")


def lock_html(text: str) -> str:
    """Put a rule first in the page that stops browsers from running scripts, loading or sending anything."""
    return _CSP + text.lstrip("\ufeff")


def _parts(path: Path):
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
            raise UnsafeFile("far more data than its size suggests")
        for i in z.infolist():
            raw = z.read(i)             # any part may hold XML, whatever its name
            if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
                xml = raw.decode("utf-16", "replace")
            elif raw.removeprefix(b"\xef\xbb\xbf").lstrip()[:1] == b"<" and b"\0" not in raw[:200]:
                xml = raw.decode("utf-8", "replace")
            elif i.filename.lower().endswith((".xml", ".rels", ".vml")) and raw.strip():
                raise UnsafeFile("text in a hidden form")
            else:
                continue                # pictures, fonts, macros (not kept)
            enc = re.match(r"""\s*<\?xml[^>]*\bencoding\s*=\s*["']([^"']*)""", xml.lstrip("\ufeff"))
            if enc and enc.group(1).lower() not in ("utf-8", "utf-16", "us-ascii", "ascii"):
                raise UnsafeFile("text in a hidden form")
            yield i.filename.lower(), xml


def check_xlsx(path: Path) -> None:
    for name, xml in _parts(path):
        # comments can split a word in two; hidden text (CDATA) may look like tags
        xml = re.sub(r"<!--.*?-->|<!\[CDATA\[(.*?)\]\]>", lambda m: html.escape(m.group(1) or ""), xml, flags=re.S)
        xml = re.sub(r"<((?:\w+:)?t)(?:\s[^<>]*)?>[^<]*</\1>", "", xml)      # what a cell says, not a formula
        if _NETWORK.search(html.unescape(xml)) or any(re.search(r"\|[^!]*!", html.unescape(f)) for f in
                                                      re.findall(r"<(?:\w+:)?f\b[^>]*>([^<]*)<", xml)):
            raise UnsafeFile("a formula that connects to the internet or another program")


def check_docx(path: Path) -> None:
    for name, xml in _parts(path):
        if name.endswith(".rels"):
            for rel in re.findall(r"<(?:\w+:)?Relationship\b[^>]*>", xml):
                rel = html.unescape(rel)
                kind = re.search(r"""\bType\s*=\s*["'][^"']*/(\w+)["']""", rel)
                if re.search(r"""TargetMode\s*=\s*["']External""", rel, re.I) and not (kind and kind.group(1) == "hyperlink"):
                    raise UnsafeFile("content that is loaded from the internet")
                if kind and kind.group(1) in ("oleObject", "package", "aFChunk", "vbaProject", "control"):
                    raise UnsafeFile("an embedded object")
        else:       # Word may split a field's name over several pieces
            fields = "".join(re.findall(r"<(?:\w+:)?instrText\b[^>]*>([^<]*)<", xml))
            fields += " ".join(re.findall(r"""\binstr\s*=\s*("[^"]*"|'[^']*')""", xml))
            if _WORD_FIELD.search(html.unescape(fields)):
                raise UnsafeFile("a field that loads other content")


def disarm_pdf(doc) -> None:
    """Remove scripts and everything that happens by itself or sends the form (links to web pages stay)."""
    bad = {"/JavaScript", "/SubmitForm", "/Launch", "/ImportData", "/GoToR", "/GoToE", "/Rendition", "/RichMediaExecute"}
    cat = doc.pdf_catalog()
    for key, sub in (("AcroForm", "XFA"), ("Names", "JavaScript"), ("Names", "EmbeddedFiles")):
        if doc.xref_get_key(cat, key)[0] == "dict" and doc.xref_get_key(cat, f"{key}/{sub}")[0] != "null":
            x = doc.get_new_xref()      # give it an object of its own, which the loop below can edit
            doc.update_object(x, doc.xref_get_key(cat, key)[1])
            doc.xref_set_key(cat, key, f"{x} 0 R")
    for x in range(1, doc.xref_length()):
        try:
            keys = doc.xref_get_keys(x)
        except Exception:       # a free entry
            continue
        for k in ("OpenAction", "AA", "XFA", "JavaScript", "EmbeddedFiles"):
            if k in keys:
                doc.xref_set_key(x, k, "null")
        if "A" in keys and (doc.xref_get_key(x, "A/S")[1] in bad or doc.xref_get_key(x, "A/Next")[0] != "null"):
            doc.xref_set_key(x, "A", "null")
        if "S" in keys and doc.xref_get_key(x, "S")[1] in bad:       # an action that stands alone
            for k in keys:
                doc.xref_set_key(x, k, "null")
    for x in range(1, doc.xref_length()):       # e.g. written directly into a page
        try:
            obj = doc.xref_object(x)
        except Exception:
            continue
        if re.search(r"/(JavaScript|JS|SubmitForm|Launch|ImportData|RichMediaExecute|XFA|OpenAction)\b(?!\s+null\b)", obj):
            raise UnsafeFile("a script or an automatic action")

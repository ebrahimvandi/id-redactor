# ID Redactor: details, command line and building from source

Just want to use the app? See the [README](../README.md).

Strip names, SSNs, addresses and other identifiers out of tax, income and personal
documents **on your own computer** before giving them to an LLM. Then put the real values
back into whatever the LLM produces: filled forms, spreadsheets, summaries.

Nothing is uploaded anywhere. OCR uses RapidOCR (PP-OCR ONNX models bundled in the
Python package) on the CPU. PDFs are handled with PyMuPDF.

## Run from source (Windows, macOS, Linux)

```bash
# one-time: install uv (https://docs.astral.sh/uv/) then, in this folder:
uv sync

# 1) redact a whole folder (PDFs, PNG/JPG/TIFF/HEIC/WebP photos & scans, sub-folders included)
uv run idredact redact "C:\Taxes\2026" -o "C:\Taxes\2026_redacted"

# 2) give ONLY  C:\Taxes\2026_redacted\for_llm  to the LLM

# 3) put identifiers back into what the LLM returned
uv run idredact fill "C:\Taxes\llm_results" --vault "C:\Taxes\2026_redacted\private" -o "C:\Taxes\final"

# or use the desktop window
uv run idredact gui
```

Results go to `<folder>_redacted` next to the source folder, or to `ID Redactor` in your user
folder if the source is in OneDrive, Dropbox or iCloud (so the private vault is not synced to the cloud).

The first run of `uv sync` downloads the Python packages (~300 MB, one time). After that,
everything works offline.

## Standalone version (Windows, no Python needed)

Double-click `dist\ID Redactor\ID Redactor.exe`. It needs no Python, uv or VS Code, and no internet. To use it on
another 64-bit Windows computer, copy the **whole folder** `dist\ID Redactor` (about 550 MB), not just the `.exe`.
The OCR models and the name recogniser for letters are included.

After changing the code, run `build_standalone.bat` to build it again (about 5 minutes). It uses its own environment in
`build\venv`. `packaging/make_release.py` then zips it with all license texts. With arguments the `.exe` works like the command line: `"ID Redactor.exe" redact "C:\Taxes" -o "C:\Out"`.

The `.exe` is not signed, so on another computer Windows may say "Windows protected your PC" the first time:
choose *More info*, then *Run anyway*.

## What you get after `redact`

```
<output>/
  for_llm/                      redacted copies that passed the leak check (they appear one by one)
    _IN_PROGRESS.txt            present only while the run is going: copies here are early previews
    W2_acme.pdf                 identifiers replaced by labelled boxes like [[TAXPAYER_SSN]]
    W2_acme.txt                 the same document as clean text with tokens (cheapest for LLMs)
    photo_1099.jpg              redacted photo (re-encoded: no EXIF/GPS)
    _ALL_DOCUMENTS.txt          every document's text in one file
    _INSTRUCTIONS_FOR_LLM.txt   how to treat the placeholders + list of token NAMES (no values)
  not_double_checked/           only if you save before, or skip, the double-check: look before sharing
  private/                      NEVER share
    needs_review/               copies that did NOT pass the check (kept out of for_llm)
    vault.json                  token -> real value (+ who-is-who profile used by fill)
    findings.json               every detection with position, detector and confidence
    review.html                 each original page with every redaction outlined next to the output
```

With `--encrypt` (or a passphrase in the window) the vault becomes `vault.json.enc`,
`findings.json` omits the values, and only `review.html` still shows the originals. Delete it
once you have reviewed it.

### Pause, stop, resume, skip
The window lists every file with its status, and what can still be skipped.

* **Pause / Continue** waits after the current page. **Stop** ends the run but keeps what was read, page by page, in
  `private/progress` (encrypted if you use a passphrase, deleted when the run is complete). Choose the same documents
  again, also after closing the app, and press **Resume**. On the command line: Ctrl+C, then the same command again
  (`--restart` starts over).
* **Skip file** leaves a file out. Its identifiers are then not known when the other files are searched.
* **Skip double-check** saves the time of reading a file a second time. The instant text check still runs. Digital PDFs then go
  to `for_llm`; scans and photos, which have no other check, stay in `not_double_checked`.
* **When should each file be saved?** With *Right away, before the double-check* (`--save-unchecked`) all files are first
  saved in `not_double_checked`, then double-checked while you already look at them. Each one moves to `for_llm` when
  it passes. Look at every page yourself before sharing anything from `not_double_checked`.
* **Look at it before sharing** means OCR could not read any text on a page that is not blank. Nothing was redacted or
  checked there.

### Early copies while it runs
You don't have to wait for the whole folder. As soon as a file has been read, redacted and
leak-checked, its copy appears in `for_llm/`, together with `for_llm/_IN_PROGRESS.txt`. These early copies
are checked against every identifier found **so far**. When the run ends, every file is checked
again against the identifiers from **all** documents. A file whose redactions are unchanged is kept
(re-checking it costs no second OCR pass). Any other file is rewritten, or moved to
`private/needs_review` if it now fails the check. Token names can change in that final pass (e.g.
`[[EMPLOYER_1_NAME]]` becomes `[[EMPLOYER_2_NAME]]` once the 1040 shows who is who), and the vault
needed by `fill` is only complete at the end. So treat early copies as a preview: the final versions
are there once `_IN_PROGRESS.txt` is gone. Use `--no-preview` to write everything only at the end.

**Always open `private/review.html` once** and skim it before sharing: red boxes were
redacted, green boxes were seen but intentionally kept (state).

### Tokens instead of plain black boxes

Every identifier becomes a consistent placeholder, so the LLM can still reason about the
documents ("the W-2 for `[[TAXPAYER_NAME]]` from `[[EMPLOYER_1_NAME]]`"):

| Token example | Meaning |
|---|---|
| `[[TAXPAYER_SSN]]`, `[[SPOUSE_FIRST_NAME]]`, `[[DEPENDENT_2_SSN]]` | people on the return |
| `[[TAXPAYER_ADDRESS]]`, `[[TAXPAYER_CITY]]`, `[[TAXPAYER_ZIP]]` | home address (the state is kept by default) |
| `[[EMPLOYER_1_NAME]]`, `[[EMPLOYER_1_EIN]]`, `[[PAYER_2_NAME]]` | employers, banks, brokers |
| `[[BANK_ROUTING]]`, `[[BANK_ACCOUNT]]` | refund direct-deposit account |

The same value always gets the same token in every file, and tokens stay stable across
runs into the same output folder.

Upload `_INSTRUCTIONS_FOR_LLM.txt` together with the documents. It tells the LLM to keep
placeholders exactly as written and to leave identity boxes blank or use the placeholder.

## What is detected

| Kind | How |
|---|---|
| SSN / ITIN (incl. `XXX-XX-1234`), EIN, routing (ABA checksum), card (Luhn), phone, e-mail | validated patterns, OCR-error tolerant |
| Values in labelled form boxes: "Your first name", "Employee's SSN", "Employer's name, address, and ZIP code", "RECIPIENT'S TIN", "Account number", "Control number", "Identity Protection PIN"... | ~120 label rules covering the 1040 & schedules, W-2, the 1099 family, 1098, W-9, pay stubs and statements. The tool finds the label, then the value in the same ruled cell (above, below, right, multi-line, comb boxes, split SSN boxes) |
| Mailing-address blocks anywhere | street / P.O. box / "City, ST 12345" patterns plus the name line above them |
| Every other occurrence of a known identifier | once a name/SSN/address is known from any document, it is found in all documents (fuzzy, "SMITH, JOHN Q", missing middle initial, OCR noise) |
| Names in letters/prose (optional) | `uv pip install spacy && uv run python -m spacy download en_core_web_md` |

**Precision guard:** the printed text of the blank IRS forms (3,000+ lines) is never
redacted. Amounts, dates and descriptions are only redacted if a pattern or label says they
are identifiers. Government toll-free numbers, `@irs.gov` addresses and IRS service-center
addresses are allowlisted.

**Kept visible by default:** state, country, occupation (they matter for tax questions).
Use `--redact-all` to hide them too, or `--keep-orgs` to keep employer/bank names visible.

### Safety nets
* PDF redaction is real: the underlying text is deleted, image pixels under a box are
  wiped, form fields are rewritten and flattened, and metadata, comments, attachments,
  links and JavaScript are dropped.
* After writing, every output is **re-read (text layer + a fresh OCR pass)** and searched for
  every original value, plus any SSN, e-mail, phone or card number that detection missed. Anything
  found is redacted again and re-checked. **A file only enters `for_llm` after it passes**; otherwise
  it stays in `private/needs_review`. (`--no-verify` turns this gate off.) File names containing
  personal data are replaced by `document_001` etc.; the review report shows which is which.
  The check cannot recognise a name or address that detection never found, so still skim the report.
* `--rasterize` outputs image-only PDFs (plus a clean text layer) for maximum safety.

## Filling forms back in (`fill`)

* Replaces `[[TOKEN]]` (also `[TOKEN]`, `{{TOKEN}}`, `<<TOKEN>>`, bare `TAXPAYER_SSN`) in
  `.txt .md .csv .json .html .xml .yaml`, Word `.docx`, Excel `.xlsx`, PDF form fields, PDF
  page text, and images.
* Understands derived tokens an LLM may invent: `[[TAXPAYER_FULL_NAME]]`,
  `[[TAXPAYER_CITY_STATE_ZIP]]`, `[[TAXPAYER_FULL_ADDRESS]]`, `[[NAMES_ON_RETURN]]`.
* **Fills identity boxes the LLM left blank** on fillable or flat forms by recognising
  their labels: name, SSN, spouse, dependents (by column), home address, routing/account,
  phone, e-mail, IP PIN, "Name(s) shown on return" (joint names), Schedule C proprietor,
  and W-9 split SSN boxes. It never fills preparer, firm, designee, payer or foreign-address
  boxes.
* `fill_report.json` lists every token replaced, every box filled, and any unknown token.

## Optional identity profile

`uv run idredact profile-template -o my_profile.yaml`, edit, then
`idredact redact ... --profile my_profile.yaml`. Listed values are redacted wherever they
appear, even unlabelled, and `extra_terms` / `never_redact` give you full control.
Teach it the printed text of other blank forms you use with
`idredact learn-blank blank_form.pdf`.

## Measured quality

The test corpus uses the real 2026 IRS PDFs (1040 both pages, W-2, 1099-INT, 1099-NEC, 1098,
Schedule B, Schedule C, W-9) filled with fake identities, plus a bank statement, a pay stub and a
letter. Each document is tested four ways: fillable PDF, flattened PDF, noisy tilted 200-DPI scan,
and perspective-warped phone photo with uneven lighting. Every filled value is ground truth:
identifiers must be covered, while amounts, dates, descriptions and every printed form word must
stay untouched.

| Input type | Identifiers | Covered (box) | Absent from LLM text | Values wrongly redacted | Printed form words wrongly redacted |
|---|---|---|---|---|---|
| Fillable + flattened PDFs (4 personas) | 768 | **100%** | **100%** | 0 of 1,792 | 0 of 37,016 |
| Scans (3 personas) | 321 | 99.1% | **100%** | 0 of 783 | 2 of 13,881 (a box number "7") |
| Phone photos (3 personas) | 321 | 99.4% | **100%** | 0 of 783 | 4 of 13,881 (partial overlap of a label word) |

Scan and photo numbers are for the first pass, measured before the verify safety net runs.
They also check that no non-identifier value silently disappears from the output (0 lost) and
that every redaction in a PDF carries a readable token.
Re-run: `uv run python tests/evaluate.py --seeds 1 2 3 --variants fillable flat scan photo`
and `uv run pytest tests/` (60 tests: units, a redact-fill round trip on real IRS forms, and an
OCR end-to-end test).

Remaining misses on scans and photos (5 of 642) are cases where OCR barely read the text: an IP
PIN of which OCR saw 2 of 6 digits, a 0.65–0.70 partial cover of a long payer name, and an account
number on a photo whose label OCR garbled. Prefer scans or PDFs over phone photos, and always
glance at `review.html`.

## Limits: please read
* Speed: 480 mostly digital documents (1-2 pages, 20 scans) took 24 minutes on an 8-core laptop. Scanned or photographed
  pages need OCR: roughly 5-10 s each, plus about as much again for the
  verification pass (`--fast` skips the OCR part of verification). Digital PDFs take 1-3 s per page: only what is not real text is read with OCR.
* Handwritten values are only caught when they are inside a labelled box (signatures) or
  OCR can read them. Check the review report for handwritten documents.
* Phone photos of forms are the hardest input (skew, glare). Token *names* may occasionally
  pick the wrong dependent number on a skewed dependents grid, even though the values are
  still redacted.
* Detection is tuned for US tax and financial paperwork. Unusual layouts may need a profile
  (`--profile`) so known values are found anywhere.
* The vault is the key to your identity. Keep the `private` folder private (or use `--encrypt`).

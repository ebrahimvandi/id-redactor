# ID Redactor

**Hide your name, SSN, address and account numbers in tax and financial documents before you share them with ChatGPT, Claude or any other AI. Then put your real details back into the result.**

Everything runs on your own computer. Your documents are never uploaded by this app.

### [⬇ Download for Windows](https://github.com/ebrahimvandi/id-redactor/releases/latest/download/ID-Redactor-Windows.zip)

Free. About 265 MB. For 64-bit Windows 10 or 11. **You do not need Python, VS Code or any other program.**

![A W-2 before and after: personal details are replaced by labels, the amounts stay readable](docs/images/before-after.png)
<sub>The person and all numbers in these pictures are made up.</sub>

## Install (one time)

1. **Download** the ZIP file with the link above.
2. **Unzip it:** right-click the file, choose **Extract All...**, then **Extract**. Do not open the app from inside the ZIP.
3. Open the new folder, then the **ID Redactor** folder, and double-click **ID Redactor.exe**.
4. Windows may say **"Windows protected your PC"**. Click **More info**, then **Run anyway**. This appears because the app
   is not signed with a paid certificate. Only do this for a copy you downloaded from this page.

Keep the whole folder together: the app does not work without the `_internal` folder next to it.
To remove the app, delete the folder. There is nothing to uninstall. (One tiny file in `%LOCALAPPDATA%\ID Redactor` remembers
that you confirmed the disclaimer.)

## Hide your details

1. Choose **A folder...** or **Files...** and pick your documents. PDFs, scans and photos all work.
2. Click **Start**. The standard settings are a good choice.
3. When it says *Finished*, click **Open 'for_llm'**.
4. **Look at every page yourself.** Click **Review report** to see each page with the hidden parts marked.
5. Give the AI only the files in **for_llm**, including `_INSTRUCTIONS_FOR_LLM.txt`.

![The app with four documents ready to start](docs/images/1-start.png)

> **Never share the `private` folder.** It holds your real details, so that they can be put back later.
> You can lock the list of details with a *Vault passphrase* before you click Start. The review report still shows your
> original pages, so delete it when you have finished checking.

## Put your real details back

The AI sees labels such as `[[TAXPAYER_NAME]]` instead of your name, and uses them in its answers.

1. Save the files the AI made for you in a folder.
2. In the app, click **Fill details back in**.
3. Choose that folder, the output folder from before (the one that contains `private`), and where to save the result.
4. Click **Fill**, then check the finished files.

Works with PDF, Word, Excel, text and image files.

For your safety, the app does not put your details into web links or formulas, and it refuses files with parts that could
send them to someone when you open the file. It also switches off scripts in PDFs and web pages. Only fill in files that you asked for yourself.

## Please read: what it cannot promise

**No tool finds everything. Always look at the pages before you share them.**

* It is made for **US tax and financial documents** (1040, W-2, 1099, 1098, W-9, bank statements, pay stubs).
  It can miss details in other kinds of documents.
* PDFs work best. In tests with made-up identities it covered all 768 details in digital PDFs, and about 99% in scans
  and phone photos on the first pass, before its double-check. Your documents may differ.
* Handwriting is often missed.
* Amounts, dates, state and job title stay visible on purpose, because the AI needs them.
* This is not tax, legal or security advice.

**Disclaimer:** ID Redactor is provided "as is", without warranty of any kind. You use it at your own risk and are
responsible for checking every result. To the fullest extent permitted by law, the author is not liable for any loss or
damage from using it, including missed personal details, identity theft, or tax and financial losses.
**[Read the full disclaimer](src/idredact/data/disclaimer.txt).** The app also shows it the first time you start it.

## Questions

**Is it really private?** The app works without internet. You can switch off Wi-Fi and try it. The usage reporting that is
built into its text recognition engine (Microsoft ONNX Runtime) is switched off. The source code is here for
anyone to check.

**Is it slow?** Digital PDFs take a few seconds per page. Scans and photos take longer, because each page is read twice.

**Mac or Linux?** There is no ready-made app, but it can be [run from source](docs/DETAILS.md).

**Something is wrong?** [Open an issue](https://github.com/ebrahimvandi/id-redactor/issues). **Never attach real documents or
personal details**, because issues are public.

**Like it?** Click the ⭐ at the top of this page. It helps other people find the app.

## For the curious

How detection works, all options, the command line, test results and building from source: [docs/DETAILS.md](docs/DETAILS.md).

## License

[GNU AGPL v3](LICENSE), with the [disclaimer](src/idredact/data/disclaimer.txt) as additional terms under section 7(a). PDF handling by [PyMuPDF](https://pymupdf.io), text recognition by
[RapidOCR](https://github.com/RapidAI/RapidOCR), name recognition by [spaCy](https://spacy.io). The download includes the
licenses of all parts in `THIRD_PARTY_LICENSES.txt`.

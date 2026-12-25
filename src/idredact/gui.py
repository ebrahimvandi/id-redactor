"""Desktop window (Tkinter, ships with Python - nothing leaves this computer)."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
import warnings
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import sv_ttk
from PIL import Image, ImageDraw, ImageTk

from .control import RunControl
from .resume import read_info

warnings.filterwarnings("ignore", category=FutureWarning)
WINDOWS, MAC = sys.platform.startswith("win"), sys.platform == "darwin"


def _open(path: str) -> None:
    if not path:
        return
    if not Path(path).exists():
        messagebox.showinfo("Not there yet", f"This does not exist:\n{path}\n\nIt is created when a redaction run finishes.")
        return
    if WINDOWS:
        os.startfile(path)  # noqa: S606
    elif MAC:
        subprocess.run(["open", path], check=False)
    else:
        env = dict(os.environ)
        if getattr(sys, "frozen", False):       # other programs need the system's libraries, not the ones packed with us
            env.pop("LD_LIBRARY_PATH", None)
            if "LD_LIBRARY_PATH_ORIG" in env:
                env["LD_LIBRARY_PATH"] = env.pop("LD_LIBRARY_PATH_ORIG")
        try:
            subprocess.Popen(["xdg-open", path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            messagebox.showinfo("Open it yourself", f"No program was found to open this:\n{path}")


def _cloud_roots() -> list[Path]:
    """Folders on this computer that OneDrive, Dropbox, iCloud or a similar service uploads."""
    roots = [os.environ.get(k) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
    roots += [Path.home() / "Dropbox", Path.home() / "iCloudDrive"]
    for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("APPDATA"), Path.home() / ".dropbox"):
        try:   # Dropbox records its real location here
            info = json.loads((Path(base) / ("info.json" if base == Path.home() / ".dropbox" else "Dropbox/info.json"))
                              .read_text(encoding="utf-8"))
            roots += [acc.get("path") for acc in info.values()]
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    if MAC:
        library = Path.home() / "Library"
        icloud = library / "Mobile Documents"
        roots += [icloud, library / "CloudStorage"]         # iCloud Drive; OneDrive, Dropbox, Google Drive...
        for name in ("Desktop", "Documents"):               # iCloud can sync these two, they then also appear in iCloud Drive
            try:
                (icloud / "com~apple~CloudDocs" / name).stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:                                 # not allowed to look: assume that it is synced
                pass
            roots.append(Path.home() / name)
    return [Path(r).resolve() for r in roots if r]


def _in_cloud(path: Path) -> bool:
    return any(path.resolve().is_relative_to(r) for r in _cloud_roots())


def default_output(folder: str | Path) -> Path:
    """'<folder>_redacted' beside the source folder. Never inside it (a later run would read
    the outputs as inputs), and never in a synced folder, which would upload the private vault."""
    folder = Path(folder)
    name = (folder.name or "documents") + "_redacted"
    out = folder.parent / name
    if not folder.name or _in_cloud(out):
        out = Path.home() / "ID Redactor" / name
    return out


# status -> (what the table says, colour)
STATUS = {
    "waiting":    ("Waiting", "dim"),
    "reading":    ("Reading", "busy"),
    "redacting":  ("Redacting", "busy"),
    "checking":   ("Double-checking", "busy"),
    "read":       ("Read, not saved yet", "part"),
    "early":      ("Early copy ready", "part"),
    "saved":      ("Saved, double-check to come", "part"),
    "done":       ("Done", "good"),
    "unread":     ("Look at it before sharing", "warn"),
    "unchecked":  ("Saved, not double-checked", "warn"),
    "held":       ("Held back", "bad"),
    "skipped":    ("Skipped", "dim"),
    "error":      ("Error", "bad"),
}
COLORS = {"dim": "#6b7280", "busy": "#2563eb", "part": "#7c8db5", "good": "#15803d", "warn": "#b45309", "bad": "#c42b1c"}
PAGE = "#eef1f6"            # behind the cards
SIDE, SIDE_ON, SIDE_TEXT, SIDE_DIM = "#14213d", "#263a66", "#ffffff", "#aab6ce"
ICON = Path(__file__).parent / "data" / "icon.png"
TERMS = Path(__file__).parent / "data" / "disclaimer.txt"
SAVE_MODES = [
    ("checked", "As soon as it is double-checked", "Copies appear in 'for_llm' one by one."),
    ("unchecked", "Right away, before the double-check",
     "All files are saved first, in 'not_double_checked'. Double-checking follows, and each file moves to 'for_llm' when it passes."),
    ("end", "Only at the end", "Nothing is saved until everything has been read."),
]


def _terms_file() -> Path:
    """Remembers that the disclaimer was confirmed."""
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config") / "ID Redactor" / "disclaimer_confirmed.txt"


def _terms_id() -> str:
    """Changes with the text, so that a new text is shown again."""
    return hashlib.sha256(TERMS.read_text(encoding="utf-8").encode()).hexdigest()


def _terms_confirmed() -> bool:
    try:
        return _terms_file().read_text(encoding="utf-8").strip() == _terms_id()
    except (OSError, ValueError):
        return False


def _count(n: int, what: str) -> str:
    return f"{n} {what}" + ("" if n == 1 else "s")


def _grab(d: tk.Toplevel) -> None:
    """Keep the user in this dialog. Linux refuses that until the dialog is really on the screen."""
    end = time.monotonic() + 2
    try:
        while not WINDOWS and not d.winfo_viewable() and time.monotonic() < end:
            d.update()
            time.sleep(0.01)
        d.grab_set()
        d.focus_force()
    except tk.TclError:         # closed meanwhile, or another program holds the mouse: the dialog works without
        pass


def _windows_setup() -> None:
    """Sharp text (Windows otherwise enlarges the window as a blurry picture on high-resolution
    screens) and our own icon in the taskbar instead of Python's."""
    if WINDOWS:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("IDRedactor.Desktop")
        except (AttributeError, OSError):
            pass


class App(tk.Tk):
    def __init__(self, ask: bool = False, terms: bool = False):
        _windows_setup()
        for last in (False, False, True):       # Windows now and then fails to open one of Tk's or the theme's files
            try:
                super().__init__()
            except tk.TclError:
                if last:
                    raise
                continue
            # a Mac scales the window itself, and always says 72
            self.px = 1.0 if MAC else self.winfo_fpixels("1i") / 96 if WINDOWS else max(1.0, self.winfo_fpixels("1i") / 96)
            try:
                self._style()
                break
            except tk.TclError:
                if not last:            # half a theme cannot be loaded again: take a new window
                    super().destroy()   # (after the last try: go on with the plain look)
        self.title("ID Redactor")
        w = min(int(1180 * self.px), self.winfo_screenwidth())
        h = min(int(840 * self.px), self.winfo_screenheight() - int(90 * self.px))
        self.geometry(f"{w}x{h}+{max(0, (self.winfo_screenwidth() - w) // 2)}+{int(10 * self.px)}")
        self.minsize(min(w, int(1000 * self.px)), min(h, int(580 * self.px)))
        self.q: queue.Queue = queue.Queue()      # functions to call on the window's thread
        self.control = RunControl()              # holds the files to skip, also before a run
        self.running = self.closing = False
        self.phase = ""                          # reading | finishing, while running
        self.rows: dict[str, dict] = {}
        self.listing = 0

        self._own_styles()
        self._sidebar()
        self.main = ttk.Frame(self, style="Page.TFrame", padding=self._pad(22, 14, 22, 16))
        self.main.pack(side="left", fill="both", expand=True)
        self.log = tk.Text(self.main, height=9, wrap="word", state="disabled", font=("Consolas", 9) if WINDOWS else "TkFixedFont", relief="flat",
                           background="#ffffff", foreground="#1c1c1c", padx=12, pady=10,
                           highlightthickness=1, highlightbackground="#d5dbe6", highlightcolor="#d5dbe6")
        self.body = ttk.Frame(self.main, style="Page.TFrame")
        self.body.pack(fill="both", expand=True)
        self.pages = {"redact": self._redact_page(), "fill": self._fill_page()}
        self._show_page("redact")
        self._refresh()
        self.protocol("WM_DELETE_WINDOW", self._close)
        if MAC:                                  # Cmd+Q: ask first if a run is going, like the close button
            self.createcommand("::tk::mac::Quit", self._close)
        self.drain_id = self.after(100, self._drain)
        then = self._ask_source if ask else lambda: None
        if terms and not _terms_confirmed():
            self.after(300, lambda: self._show_terms(then))
        else:
            self.after(300, then)

    def _style(self):
        sv_ttk.set_theme("light", self)
        system = tkfont.nametofont("TkDefaultFont", self).actual("family")
        for name in tkfont.names(self):          # the theme's sizes are pixels: scale them with the screen
            if name.startswith("SunValley"):
                f = tkfont.nametofont(name, self)
                size = int(f.cget("size"))
                if size < 0:
                    f.configure(size=round(size * self.px))
                if not WINDOWS:         # the theme names fonts of Windows: use the system's own
                    bold = "Semibold" in str(f.cget("family"))
                    f.configure(family=system, weight="bold" if bold else "normal")
        ttk.Style(self).configure("Treeview", rowheight=int(28 * self.px))

    def _pad(self, *sizes: int) -> tuple[int, ...]:
        """Sizes for a normal screen -> pixels on this one."""
        return tuple(round(n * self.px) for n in sizes)

    def _own_styles(self):
        """Our look on top of the theme. Also works on the plain look, if the theme could not be loaded."""
        st = ttk.Style(self)
        self.configure(background=PAGE)
        st.configure("Page.TFrame", background=PAGE)
        st.configure("Card.TFrame", background=PAGE)
        # no room for the arrows of a tree: our tables are flat lists
        st.layout("Treeview.Item", [("Treeitem.padding", {"sticky": "nswe", "children": [
            ("Treeitem.image", {"side": "left", "sticky": ""}), ("Treeitem.text", {"side": "left", "sticky": ""})]})])
        st.configure("Treeview.Item", padding=self._pad(6, 0, 0, 0))
        self.icon = Image.open(ICON)
        self.icon_photo = ImageTk.PhotoImage(self.icon, master=self)
        self.iconphoto(True, self.icon_photo)
        self.dots = {}
        for tag, color in COLORS.items():       # drawn large and shrunk, for smooth edges
            size, big = round(10 * self.px), round(10 * self.px) * 8
            im = Image.new("RGBA", (size + round(8 * self.px), size))
            dot = Image.new("RGBA", (big, big))
            ImageDraw.Draw(dot).ellipse((0, 0, big - 1, big - 1), fill=color)
            im.paste(dot.resize((size, size), Image.LANCZOS), (0, 0))
            self.dots[tag] = ImageTk.PhotoImage(im, master=self)

    def _sidebar(self):
        side = tk.Frame(self, background=SIDE, width=self._pad(216)[0])
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        brand = tk.Frame(side, background=SIDE)
        brand.pack(fill="x", padx=self._pad(18)[0], pady=self._pad(20, 24))
        size = self._pad(34)[0]
        self.logo = ImageTk.PhotoImage(self.icon.resize((size, size), Image.LANCZOS), master=self)
        tk.Label(brand, image=self.logo, background=SIDE).pack(side="left")
        tk.Label(brand, text="ID Redactor", font="SunValleyBodyLargeFont", background=SIDE,
                 foreground=SIDE_TEXT).pack(side="left", padx=self._pad(10)[0])

        def button(text, command):
            look = dict(text=text, anchor="w", relief="flat", borderwidth=0, cursor="hand2",
                        font="SunValleyBodyFont", background=SIDE, foreground=SIDE_TEXT, activebackground=SIDE_ON,
                        activeforeground=SIDE_TEXT, padx=self._pad(14)[0], pady=self._pad(6)[0],
                        highlightthickness=1, highlightbackground=SIDE, highlightcolor=SIDE_DIM)
            if not MAC:
                return tk.Button(side, command=command, **look)
            b = tk.Label(side, takefocus=True, **look)      # buttons on a Mac ignore colours: white text on white
            for event in ("<ButtonRelease-1>", "<space>", "<Return>"):
                b.bind(event, lambda _: command())
            return b
        self.nav = {}
        for name, text in (("redact", "Redact documents"), ("fill", "Fill details back in")):
            self.nav[name] = button(text, lambda n=name: self._show_page(n))
            self.nav[name].pack(fill="x", padx=self._pad(10)[0], pady=self._pad(2)[0])
        tk.Label(side, text="Private by design.\nEverything stays on\nthis computer.", justify="left", anchor="w",
                 font="SunValleyCaptionFont", background=SIDE, foreground=SIDE_DIM).pack(
            side="bottom", fill="x", padx=self._pad(22)[0], pady=self._pad(8, 18))
        self.log_btn = button("Show activity log", self._toggle_log)
        self.log_btn.pack(side="bottom", fill="x", padx=self._pad(10)[0])

        button("Disclaimer", self._show_terms).pack(side="bottom", fill="x", padx=self._pad(10)[0])

    def _show_terms(self, then=None):
        """The disclaimer. With 'then' (first start) it must be confirmed before going on; closing it closes the app."""
        self.lift()
        d = tk.Toplevel(self)
        d.title("Disclaimer")
        d.transient(self)
        f = ttk.Frame(d, padding=self._pad(20)[0])
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Please read this before you use ID Redactor" if then else "Disclaimer",
                  font="SunValleyBodyLargeFont").pack(anchor="w")
        ttk.Label(f, text="It can miss personal details. Look at every page yourself before you share it.",
                  foreground=COLORS["bad"], font="SunValleyBodyStrongFont").pack(anchor="w", pady=self._pad(6, 10))

        def confirm():
            try:
                _terms_file().parent.mkdir(parents=True, exist_ok=True)
                _terms_file().write_text(_terms_id(), encoding="utf-8")
            except OSError as e:        # then it is simply shown again next time
                self._say(f"could not remember the confirmation: {e}")
            d.destroy()
            then()
        b = ttk.Frame(f)                # bottom first, so that a small screen shrinks the text and not the buttons
        b.pack(side="bottom", fill="x", pady=(self._pad(12)[0], 0))
        if then:
            ttk.Button(b, text="I have read this and understand", style="Accent.TButton", command=confirm).pack(side="right")
            ttk.Button(b, text="Close the app", command=self.destroy).pack(side="right", padx=self._pad(8)[0])
            d.protocol("WM_DELETE_WINDOW", self.destroy)
        else:
            ttk.Button(b, text="Close", command=d.destroy).pack(side="right")
        t = ttk.Frame(f)
        t.pack(fill="both", expand=True)
        text = tk.Text(t, wrap="word", font="SunValleyBodyFont", relief="flat", background="#ffffff", foreground="#1c1c1c",
                       padx=self._pad(12)[0], pady=self._pad(10)[0])
        sb = ttk.Scrollbar(t, command=text.yview)
        text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        text.insert("1.0", TERMS.read_text(encoding="utf-8").strip())
        text.configure(state="disabled")
        w, h = min(int(760 * self.px), self.winfo_width()), min(int(620 * self.px), self.winfo_height())
        d.geometry(f"{w}x{h}+{self.winfo_rootx() + (self.winfo_width() - w) // 2}+{self.winfo_rooty() + (self.winfo_height() - h) // 2}")
        d.update_idletasks()
        _grab(d)
        return d

    def _show_page(self, name: str):
        for n, page in self.pages.items():
            if n == name:
                page.pack(fill="both", expand=True)
            else:
                page.pack_forget()
            self.nav[n].configure(background=SIDE_ON if n == name else SIDE)

    def _page(self, title: str, subtitle: str) -> ttk.Frame:
        f = ttk.Frame(self.body, style="Page.TFrame")
        ttk.Label(f, text=title, background=PAGE, font="SunValleySubtitleFont").pack(anchor="w")
        ttk.Label(f, text=subtitle, background=PAGE, foreground=COLORS["dim"]).pack(anchor="w", pady=self._pad(0, 10))
        return f

    def _card(self, parent, **pack) -> ttk.Frame:
        card = ttk.Frame(parent, style="Card.TFrame", padding=self._pad(16, 12, 16, 12))
        card.pack(**{"fill": "x", **pack})
        return card

    def _table(self, parent, columns) -> ttk.Treeview:
        """columns: (name, heading, width, grows); the first one also carries the status dot."""
        t = ttk.Frame(parent)
        t.pack(fill="both", expand=True, pady=(self._pad(10)[0], 0))
        table = ttk.Treeview(t, columns=[c[0] for c in columns[1:]], height=3)
        for i, (name, text, width, grows) in enumerate(columns):
            name = name if i else "#0"
            table.heading(name, text=text, anchor="w")
            table.column(name, width=int(width * self.px), stretch=grows, anchor="w")
        for tag in ("dim", "warn", "bad"):      # the others are told apart by their dot
            table.tag_configure(tag, foreground=COLORS[tag])
        sb = ttk.Scrollbar(t, command=table.yview)
        table.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        return table

    # ------------------------------------------------------------------ choosing the source
    def _ask_source(self):
        """Startup question: work on a folder or on individual files?"""
        # VS Code may open on top of us, so come to the front while asking
        self.lift()
        d = tk.Toplevel(self)
        d.title("What do you want to work on?")
        d.resizable(False, False)
        d.transient(self)
        d.attributes("-topmost", True)
        f = ttk.Frame(d, padding=24)
        f.pack()
        ttk.Label(f, text="Which documents do you want to redact?", font="SunValleyBodyLargeFont").pack(pady=(0, 16))

        def pick(chooser):
            d.destroy()
            chooser()
        b = ttk.Frame(f)
        b.pack()
        ttk.Button(b, text="A folder...", style="Accent.TButton", command=lambda: pick(self._choose_folder)).pack(side="left", padx=4)
        ttk.Button(b, text="Files...", command=lambda: pick(self._choose_files)).pack(side="left", padx=4)
        ttk.Button(b, text="Later", command=d.destroy).pack(side="left", padx=4)
        d.update_idletasks()
        d.geometry(f"+{self.winfo_rootx() + (self.winfo_width() - d.winfo_width()) // 2}+{self.winfo_rooty() + int(160 * self.px)}")
        _grab(d)

    def _choose_folder(self):
        p = filedialog.askdirectory(parent=self, title="Folder with your documents")
        if p:
            self._set_source(p)

    def _choose_files(self):
        from .ingest import SUPPORTED
        ps = filedialog.askopenfilenames(parent=self, title="Documents to redact", filetypes=[
            ("PDFs and images", " ".join("*" + e for e in sorted(SUPPORTED) + ([] if WINDOWS else sorted(
                e.upper() for e in SUPPORTED)))), ("All", "*.*" if WINDOWS else "*")])
        if ps:
            self._set_source(str(Path(ps[0]).parent), [Path(p) for p in ps])

    def _set_source(self, folder: str, files: list[Path] | None = None):
        self.r_files = files or []
        self.r_files_label = _count(len(self.r_files), "file") + ": " + ", ".join(p.name for p in self.r_files)
        self.r_in.set(self.r_files_label if files else folder)
        self.r_out.set(str(default_output(folder)))
        self._list_files()

    def _source(self) -> str | list[Path]:
        """The chosen files, unless the box has since been edited to a folder path."""
        text = self.r_in.get()
        return self.r_files if self.r_files and text == self.r_files_label else text

    def _list_files(self):
        """Fill the table before anything runs, so files can be skipped up front."""
        source = self._source()
        if self.running or not source:
            return
        info = read_info(self.r_out.get()) or {}
        self.control = RunControl(skip=info.get("skip", ()), skip_check=info.get("skip_check", ()))
        self.listing += 1
        mine = self.listing

        def work():         # a big or cloud folder takes a while
            from .ingest import plan_inputs
            try:
                ids = plan_inputs(source)[1]
            except (OSError, ValueError) as e:
                self._say(f"could not list the documents: {e}")
                ids = []
            self.q.put(lambda: self._show_files(ids) if mine == self.listing and not self.running else None)
        self.headline.set("Looking for documents...")
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ layout
    def _row(self, parent, r, label, var, kind="dir"):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=4)
        ttk.Entry(parent, textvariable=var).grid(row=r, column=1, sticky="we")

        def browse():
            p = filedialog.askdirectory() if kind == "dir" else filedialog.askopenfilename(
                filetypes=[("YAML", "*.yaml *.yml"), ("All", "*.*" if WINDOWS else "*")])
            if p:
                var.set(p)
        ttk.Button(parent, text="Browse...", command=browse).grid(row=r, column=2, padx=(8, 0), sticky="we")
        parent.columnconfigure(1, weight=1)

    def _redact_page(self) -> ttk.Frame:
        page = self._page("Redact documents", "Replace names, numbers and addresses with placeholders before you share "
                                              "documents with an AI assistant.")
        self.r_in, self.r_out, self.r_prof, self.r_pw = (tk.StringVar() for _ in range(4))
        self.r_files: list[Path] = []
        self.r_files_label = ""
        self.o_state = tk.BooleanVar(value=True)
        self.o_orgs = tk.BooleanVar(value=False)
        self.o_verify = tk.BooleanVar(value=True)
        self.o_raster = tk.BooleanVar(value=False)
        self.o_save = tk.StringVar(value="checked")

        # what to work on
        self.setup = src = self._card(page)
        ttk.Label(src, text="Your documents").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=4)
        e = ttk.Entry(src, textvariable=self.r_in)
        e.grid(row=0, column=1, sticky="we")
        e.bind("<Return>", lambda _: self._list_files())
        b = ttk.Frame(src)
        b.grid(row=0, column=2, padx=(8, 0))
        ttk.Button(b, text="Folder...", command=self._choose_folder).pack(side="left")
        ttk.Button(b, text="Files...", command=self._choose_files).pack(side="left", padx=(6, 0))
        self._row(src, 1, "Output folder", self.r_out)

        # settings (folded away while running, to make room for the table)
        self.settings = st = self._card(page)
        left = ttk.Frame(st)
        left.pack(side="left", fill="both", expand=True, padx=(0, self._pad(20)[0]))
        ttk.Label(left, text="When to save each file", font="SunValleyBodyStrongFont").pack(anchor="w", pady=(0, 4))
        for value, text, hint in SAVE_MODES:
            ttk.Radiobutton(left, text=text, value=value, variable=self.o_save).pack(anchor="w")
            ttk.Label(left, text=hint, foreground=COLORS["dim"], font="SunValleyCaptionFont",
                      wraplength=int(380 * self.px)).pack(anchor="w", padx=(int(30 * self.px), 0), pady=(0, 2))
        right = ttk.Frame(st)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Options", font="SunValleyBodyStrongFont").pack(anchor="w", pady=(0, 4))
        for text, var in (("Double-check by reading every page again (slower, safer)", self.o_verify),
                          ("Keep state and country visible", self.o_state),
                          ("Keep employer, payer and bank names visible", self.o_orgs),
                          ("Image-only PDFs (maximum safety)", self.o_raster)):
            ttk.Checkbutton(right, text=text, variable=var).pack(anchor="w")
        more = ttk.Frame(right)
        more.pack(fill="x", pady=(4, 0))
        self._row(more, 0, "Identity profile", self.r_prof, kind="file")
        ttk.Label(more, text="Vault passphrase").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        ttk.Entry(more, textvariable=self.r_pw, show="\u2022").grid(row=1, column=1, sticky="we")
        ttk.Label(more, text="optional", foreground=COLORS["dim"]).grid(row=1, column=2, padx=(8, 0), sticky="w")

        # run
        self.run_card = f = self._card(page, fill="both", expand=True, pady=(self._pad(10)[0], 0))
        b = ttk.Frame(f)
        b.pack(fill="x")
        self.r_btn = ttk.Button(b, text="Start", style="Accent.TButton", width=10, command=self._run_redact)
        self.r_btn.pack(side="left")
        self.pause_btn = ttk.Button(b, text="Pause", width=10, command=self._pause)
        self.pause_btn.pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(b, text="Stop", width=8, command=self._stop)
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.over_btn = ttk.Button(b, text="Start over", command=lambda: self._run_redact(resume=False))
        self.set_btn = ttk.Button(b, text="", command=lambda: self._show_settings(not self.settings.winfo_manager()))
        self.set_btn.pack(side="right")
        self._show_settings(True)
        self.headline = tk.StringVar(value="Choose your documents to begin.")
        ttk.Label(f, textvariable=self.headline).pack(fill="x", pady=(10, 4))
        self.bar = ttk.Progressbar(f, maximum=1.0)
        self.bar.pack(fill="x")

        # bottom first, so that a small window shrinks the table and not the buttons
        b = ttk.Frame(f)
        b.pack(side="bottom", fill="x", pady=(10, 0))
        self.skip_btn = ttk.Button(b, text="Skip file", command=self._skip_files)
        self.skip_btn.pack(side="left")
        self.check_btn = ttk.Button(b, text="Skip double-check", command=self._skip_checks)
        self.check_btn.pack(side="left", padx=(8, 0))
        self.copy_btn = ttk.Button(b, text="Open copy", command=self._open_copy)
        self.copy_btn.pack(side="left", padx=(8, 0))
        ttk.Button(b, text="Review report", command=lambda: self._open_out("private", "review.html")).pack(side="right")
        ttk.Button(b, text="Open 'for_llm'", command=lambda: self._open_out("for_llm")).pack(side="right", padx=(0, 8))
        self.early_btn = ttk.Button(b, text="Open 'not_double_checked'", command=lambda: self._open_out("not_double_checked"))

        self.table = self._table(f, (("file", "File", 240, True), ("status", "Status", 200, False),
                                     ("detail", "Details", 310, True), ("skip", "You can still skip", 150, False)))
        self.empty = ttk.Frame(self.table)
        ttk.Label(self.empty, text="Your documents will be listed here", font="SunValleyBodyStrongFont").pack()
        ttk.Label(self.empty, text="PDFs, scans and photos, sub-folders included", foreground=COLORS["dim"]).pack()
        self.empty.place(relx=0.5, rely=0.55, anchor="center")
        self.table.bind("<<TreeviewSelect>>", lambda _: self._refresh())
        self.table.bind("<Command-a>" if MAC else "<Control-a>", lambda _: self.table.selection_set(self.table.get_children()))
        self.table.bind("<Double-1>", lambda _: self._open_copy())
        self.r_out.trace_add("write", lambda *_: self._refresh())
        return page

    def _fill_page(self) -> ttk.Frame:
        page = self._page("Fill details back in", "Put your real details back into the files the AI assistant returned.")
        self.f_in, self.f_vault, self.f_out, self.f_pw = (tk.StringVar() for _ in range(4))
        g = self._card(page)
        self._row(g, 0, "Files from the AI assistant", self.f_in)
        self._row(g, 1, "Redaction output (has 'private')", self.f_vault)
        self._row(g, 2, "Save filled files in", self.f_out)
        ttk.Label(g, text="Vault passphrase").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(g, textvariable=self.f_pw, show="\u2022").grid(row=3, column=1, sticky="we")
        ttk.Label(g, text="if you set one", foreground=COLORS["dim"]).grid(row=3, column=2, padx=(8, 0), sticky="w")
        f = self._card(page, fill="both", expand=True, pady=(self._pad(10)[0], 0))
        b = ttk.Frame(f)
        b.pack(fill="x")
        self.f_btn = ttk.Button(b, text="Fill", style="Accent.TButton", width=10, command=self._run_fill)
        self.f_btn.pack(side="left")
        ttk.Button(b, text="Open filled folder", command=lambda: _open(self.f_out.get())).pack(side="left", padx=8)
        self.f_headline = tk.StringVar(value="Choose the three folders to begin.")
        ttk.Label(f, textvariable=self.f_headline).pack(fill="x", pady=(10, 0))
        self.f_table = self._table(f, (("file", "File", 290, True), ("tokens", "Placeholders replaced", 170, False),
                                       ("slots", "Blank fields filled", 150, False), ("note", "Needs attention", 280, True)))
        return page

    def _show_settings(self, show: bool):
        if show:
            self.settings.pack(fill="x", pady=(self._pad(10)[0], 0), before=self.run_card)
        else:
            self.settings.pack_forget()
        self.set_btn.configure(text="Hide settings" if show else "Show settings")

    def _toggle_log(self, show: bool | None = None):
        shown = bool(self.log.winfo_manager())
        show = not shown if show is None else show
        if show and not shown:
            self.log.pack(side="bottom", fill="x", pady=(self._pad(10)[0], 0), before=self.body)
        elif not show:
            self.log.pack_forget()
        self.log_btn.configure(text="Hide activity log" if show else "Show activity log")

    # ------------------------------------------------------------------ the table
    def _show_files(self, ids: list[str]):
        self.rows = {i: {"status": "skipped" if i in self.control.skip else "waiting", "detail": "", "path": None,
                         "read": 0.0, "final": False} for i in ids}
        self.table.delete(*self.table.get_children())
        for i in ids:
            self.table.insert("", "end", iid=i)
            self._draw(i)
        if ids:
            self.empty.place_forget()
        else:
            self.empty.place(relx=0.5, rely=0.55, anchor="center")
        if not self.running:
            info = read_info(self.r_out.get())
            self.headline.set("No PDFs or images found there." if not ids else _count(len(ids), "file") + ". " + (
                f"An earlier run was stopped after reading {info.get('read', 0)} of {info.get('total', len(ids))}: Resume continues it."
                if info else "Select files to skip them, or press Start."))
        self._refresh()

    def _can_skip(self, doc_id: str) -> tuple[bool, bool]:
        """(the file, its double-check): what can still be skipped, or un-skipped."""
        row = self.rows[doc_id]
        if not self.running:
            return True, doc_id not in self.control.skip
        if doc_id in self.control.skip:
            return self.phase == "reading", False       # include again: only while files are still being read
        if row["final"] or row["status"] == "error":
            return False, False
        return True, row["status"] not in ("early", "unchecked")

    def _draw(self, doc_id: str):
        row = self.rows[doc_id]
        text, tag = STATUS[row["status"]]
        detail = row["detail"]
        no_check = doc_id in self.control.skip_check and not row["final"] and row["status"] != "skipped"
        if no_check:
            detail = (detail + ", " if detail else "") + "double-check skipped"
        file, check = self._can_skip(doc_id)
        skip = [] if doc_id in self.control.skip else ["file"] * file + ["double-check"] * (check and not no_check)
        self.table.item(doc_id, text=doc_id, image=self.dots[tag], values=(text, detail, ", ".join(skip) if self.running or not row["final"] else ""),
                        tags=(tag,))

    def _refresh(self):
        """Enable what makes sense now."""
        def on(btn, yes):
            btn.state(["!disabled" if yes else "disabled"])
        sel = [i for i in self.table.selection() if i in self.rows]
        files = [i for i in sel if self._can_skip(i)[0]]
        checks = [i for i in sel if self._can_skip(i)[1]]
        self.skip_btn.configure(text="Include again" if files and all(i in self.control.skip for i in files) else "Skip file")
        self.check_btn.configure(text="Double-check again" if checks and all(i in self.control.skip_check for i in checks)
                                 else "Skip double-check")
        on(self.skip_btn, files)
        on(self.check_btn, checks)
        on(self.copy_btn, len(sel) == 1 and self.rows[sel[0]]["path"])
        unfinished = not self.running and read_info(self.r_out.get()) if self.r_out.get() else None
        self.r_btn.configure(text="Resume" if unfinished else "Start")
        on(self.r_btn, not self.running)
        on(self.pause_btn, self.running and not self.closing)
        on(self.stop_btn, self.running and not self.closing)
        self.pause_btn.configure(text="Continue" if self.running and self.control.paused else "Pause")
        if unfinished:
            self.over_btn.pack(side="left", padx=(8, 0))
        else:
            self.over_btn.pack_forget()
        if self.r_out.get() and (Path(self.r_out.get()) / "not_double_checked").exists():
            self.early_btn.pack(side="right", padx=(0, 8))
        else:
            self.early_btn.pack_forget()

    def _toggle(self, chosen: set, which: int):
        ids = [i for i in self.table.selection() if i in self.rows and self._can_skip(i)[which]]
        undo = bool(ids) and all(i in chosen for i in ids)
        for i in ids:
            (chosen.discard if undo else chosen.add)(i)
            row = self.rows[i]
            if which == 0 and (undo or not self.running or row["status"] == "waiting"):
                row.update(status="waiting" if undo else "skipped", detail="", final=False)
            elif which == 0:
                row["detail"] = "skipping..."
            self._draw(i)
        self._refresh()

    def _skip_files(self):
        self._toggle(self.control.skip, 0)

    def _skip_checks(self):
        self._toggle(self.control.skip_check, 1)

    def _open_copy(self):
        sel = self.table.selection()
        if len(sel) == 1 and self.rows[sel[0]]["path"]:
            _open(self.rows[sel[0]]["path"])

    def _open_out(self, *parts: str):
        if self.r_out.get():
            _open(str(Path(self.r_out.get()).joinpath(*parts)))

    # ------------------------------------------------------------------ news from the running thread
    def _say(self, msg: str) -> None:
        self.q.put(lambda: self._log(msg))

    def _log(self, msg: str):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _drain(self):
        try:
            while True:
                self.q.get_nowait()()
        except queue.Empty:
            pass
        self.drain_id = self.after(100, self._drain)

    def destroy(self):
        self.after_cancel(self.drain_id)
        super().destroy()

    def _event(self, doc_id: str | None, status: str, info: dict):
        """See RunControl for the possible values."""
        if doc_id is None:
            if status == "files":
                self._show_files(info["ids"])
            elif status in ("cross", "final", "report"):
                self.phase = "finishing"
                self.headline.set({"cross": "Comparing identifiers across all files...", "final": "Finishing each file...",
                                   "report": "Writing the review report..."}[status])
                for i in self.rows:
                    self._draw(i)
            elif status == "paused":
                self.headline.set("Paused. Nothing is lost: press Continue to go on.")
            self._refresh()
            return
        row = self.rows.get(doc_id)
        if row is None:
            return
        row["status"] = status
        row["path"] = info.get("path") or (row["path"] if status not in ("redacting", "skipped", "error") else None)
        row["detail"] = info.get("detail") or ""
        if info.get("pages", 1) > 1:
            row["detail"] = f"page {info['page']} of {info['pages']}"
        if self.phase == "finishing" and status in ("done", "unchecked", "held", "skipped", "error"):
            row["final"] = True
            if status in ("done", "unchecked"):
                row["detail"] = _count(info["redacted"], "identifier") + " redacted"
            elif status == "held" and not row["detail"]:
                row["detail"] = _count(info["leaks"], "possible leak") + ", see the review report"
            if info.get("unread") and status in ("done", "unchecked"):
                row["status"] = "unread"
                row["detail"] = "No text could be read on page " + ", ".join(str(p + 1) for p in info["unread"])
            if info.get("leftover"):
                row["detail"] = "Close and delete the outdated " + ", ".join(info["leftover"])
        if self.phase == "reading":
            row["read"] = 1.0 if status in ("read", "early", "saved", "unchecked", "error", "skipped") else max(
                row["read"], 0.6 * (info["page"] - 1) / info["pages"] if status == "reading" else 0.6)
        self._draw(doc_id)
        self._progress(doc_id, status)
        self._refresh()

    def _progress(self, doc_id: str, status: str):
        rows = list(self.rows.values())
        n = len(rows) or 1
        first = 0.85 if self.o_save.get() == "checked" else 0.5     # share of the work done in the reading pass
        self.bar["value"] = sum(first * r["read"] + (1 - first) * r["final"] for r in rows) / n
        if self.control.paused:
            return
        busy = STATUS[status][0].lower() + " " + doc_id if STATUS[status][1] == "busy" else ""
        count = (f"{sum(r['read'] == 1.0 for r in rows)} of {n} read" if self.phase == "reading"
                 else f"{sum(r['final'] for r in rows)} of {n} finished")
        self.headline.set(count + (f"  \u00b7  {busy}" if busy else ""))

    # ------------------------------------------------------------------ actions
    def _thread(self, target, done):
        """Run target in the background, then done(error or None) on the window's thread."""
        def run():
            err = None
            try:
                target()
            except Exception as e:  # show, don't crash the window
                err = "".join(traceback.format_exception_only(type(e), e)).strip()
                self._say("ERROR: " + err)
            self.q.put(lambda: done(err))
        threading.Thread(target=run, daemon=True).start()

    def _lock_setup(self, locked: bool):
        def walk(w):
            for c in w.winfo_children():
                if "state" in c.keys() and not isinstance(c, (ttk.Label, ttk.LabelFrame)):
                    c.state(["disabled" if locked else "!disabled"])
                walk(c)
        walk(self.setup)
        walk(self.settings)

    def _pause(self):
        if self.control.paused:
            self.control.resume()
            self.headline.set("Continuing...")
        else:
            self.control.pause()
            self.headline.set("Pausing after the current page...")
        self._refresh()

    def _stop(self):
        self.control.stop()
        self.closing = True
        self.headline.set("Stopping after the current page. What was read so far is kept...")
        self._refresh()

    def _close(self):
        if self.running and not self.closing:
            if not messagebox.askokcancel("Stop and close?", "A run is in progress. It stops after the current page and what was "
                                          "read so far is kept, so you can resume it later with the same documents."):
                return
            self.quit_after = True
            self._stop()
        elif self.running and not self.quit_after:
            self.quit_after = True       # already stopping: close when it has
        else:
            self.destroy()

    quit_after = False

    def _run_redact(self, resume: bool = True):
        if self.running:
            return
        if not self.r_in.get() or not self.r_out.get():
            messagebox.showwarning("Missing", "Choose your documents and an output folder.")
            return
        if not resume and not messagebox.askokcancel(
                "Start over?", "Forget what the stopped run has read, and read every page again?", default="cancel"):
            return
        if _in_cloud(Path(self.r_out.get())) and not messagebox.askokcancel(
                "Synced folder", "The output folder is inside OneDrive, Dropbox, iCloud or a similar service. The 'private' folder with "
                "your real identifiers would be uploaded there.\n\nContinue anyway?", default="cancel", icon="warning"):
            return
        from .config import Settings
        st = Settings()
        if not self.o_state.get():
            st.keep_fields = {"occupation"}
        st.redact_org_names = not self.o_orgs.get()
        st.verify = True
        st.verify_ocr = self.o_verify.get()
        st.rasterize_pdf = self.o_raster.get()
        st.preview = self.o_save.get() == "checked"
        st.save_unchecked = self.o_save.get() == "unchecked"
        source, out = self._source(), self.r_out.get()
        profile, passphrase = self.r_prof.get() or None, self.r_pw.get() or None
        self.control = ctl = RunControl(lambda *a: self.q.put(lambda: self._event(*a)),
                                        skip=self.control.skip, skip_check=self.control.skip_check)
        self.running, self.closing, self.phase = True, False, "reading"
        self.bar["value"] = 0
        self.headline.set("Starting...")
        self._show_settings(False)
        self._lock_setup(True)
        self._refresh()
        result = []

        def work():
            from .pipeline import redact_folder
            result.append(redact_folder(source, out, st, profile_path=profile, passphrase=passphrase, progress=self._say,
                                        control=ctl, resume=resume))
        self._thread(work, lambda err: self._redact_done(result[0] if result else None, err))

    def _redact_done(self, s, err: str | None):
        self.running = self.closing = False
        self.phase = ""
        self._lock_setup(False)
        if self.quit_after:
            self.destroy()
            return
        if s is None:
            self.headline.set("The run could not finish: " + (err or ""))
            self._show_settings(True)
            messagebox.showerror("The run could not finish", err)
        elif s.stopped:
            self.headline.set("Stopped. What was read so far is kept: press Resume to continue, now or another day.")
        else:
            held, early = sum(d.held for d in s.docs), sum(d.unchecked for d in s.docs)
            skipped, errors = sum(d.skipped for d in s.docs), sum(bool(d.error) for d in s.docs)
            text = f"Finished: {_count(len(s.docs) - held - early - skipped - errors, 'file')} ready in 'for_llm'"
            for n, what in ((held, "held back"), (early, "not double-checked"), (skipped, "skipped"), (errors, "with errors")):
                text += f"  \u00b7  {n} {what}" if n else ""
            unread = sum(bool(d.unread) for d in s.docs)
            text += f"  \u00b7  {unread} to look at yourself" if unread else ""
            self.headline.set(text + ".  Skim the review report before sharing.")
            self.bar["value"] = 1.0
            self._log(f"\nDone in {s.seconds:.0f}s - {_count(sum(d.n_redacted for d in s.docs), 'identifier')} redacted in {_count(len(s.docs), 'file')}.\n"
                      "Share ONLY the 'for_llm' folder. Keep 'private' to yourself.")
        for i in self.rows:
            self._draw(i)
        self._refresh()

    def _run_fill(self):
        if not self.f_in.get() or not self.f_vault.get() or not self.f_out.get():
            messagebox.showwarning("Missing", "Choose all three folders.")
            return
        source, vault, out, pw = self.f_in.get(), self.f_vault.get(), self.f_out.get(), self.f_pw.get() or None

        results = []

        def work():
            from .fill import fill_folder
            for r in fill_folder(source, vault, out, passphrase=pw, progress=self._say):
                results.append(r)
                line = f"  {Path(r.file).name}: {r.tokens_replaced} token(s) replaced, {len(r.slots_filled)} blank field(s) filled"
                if r.unresolved:
                    line += f", UNRESOLVED {r.unresolved}"
                if r.error:
                    line += f", ERROR {r.error}"
                self._say(line)
        self.f_table.delete(*self.f_table.get_children())
        self.f_headline.set("Filling...")
        self.f_btn.state(["disabled"])
        self._thread(work, lambda err: self._fill_done(results, err))

    def _fill_done(self, results: list, err: str | None):
        self.f_btn.state(["!disabled"])
        for r in results:
            note = r.error or ("Unknown placeholders: " + ", ".join(map(str, r.unresolved)) if r.unresolved else "")
            tag = "bad" if r.error else "warn" if r.unresolved else "good"
            self.f_table.insert("", "end", text=Path(r.file).name, image=self.dots[tag], tags=(tag,),
                                values=(r.tokens_replaced, len(r.slots_filled), note))
        if err:
            self.f_headline.set("The files could not be filled: " + err)
        elif not results:
            self.f_headline.set("No files to fill were found in that folder.")
        else:
            self.f_headline.set(f"Finished: {_count(len(results), 'file')}. Review the filled files before filing.")


def main(ask: bool = False):
    App(ask=ask, terms=True).mainloop()


if __name__ == "__main__":
    main()

"""Start of the standalone app: opens the window. With arguments it is the command line tool."""
import multiprocessing
import os
import sys
import traceback

os.environ["ORT_DISABLE_TELEMETRY"] = "1"    # before anything loads the OCR engine: it reports usage to Microsoft otherwise


def main() -> int:
    multiprocessing.freeze_support()
    for name in ("stdout", "stderr"):       # a window has no console: libraries that print would fail
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    sys.argv = [a for a in sys.argv if not a.startswith("-psn_")]      # a Mac may add this when the app is double-clicked
    if len(sys.argv) > 1:
        from idredact.cli import main as cli
        return cli()
    try:
        from idredact.gui import main as gui
        gui(ask=True)
    except Exception:
        text, title = traceback.format_exc()[-1500:], "ID Redactor could not start"
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
        elif sys.platform == "darwin":
            import subprocess
            subprocess.run(["osascript", "-e", "on run a", "-e", "display alert (item 1 of a) message (item 2 of a) as critical",
                            "-e", "end run", title, text], check=False)
        else:
            print(f"{title}\n{text}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

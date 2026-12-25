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
    if len(sys.argv) > 1:
        from idredact.cli import main as cli
        return cli()
    try:
        from idredact.gui import main as gui
        gui(ask=True)
    except Exception:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, traceback.format_exc()[-1500:], "ID Redactor could not start", 0x10)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

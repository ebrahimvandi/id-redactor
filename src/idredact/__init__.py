# License: GNU AGPL v3 (see LICENSE). Additional terms under its section 7(a), for all files of this
# package: see data/disclaimer.txt.
def hello() -> str:
    return "Hello from idredact!"
import os as _os

# The OCR engine (ONNX Runtime) reports usage to Microsoft unless this is set before it is loaded.
_os.environ["ORT_DISABLE_TELEMETRY"] = "1"

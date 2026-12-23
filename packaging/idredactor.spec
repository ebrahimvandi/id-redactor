# PyInstaller recipe for the version that needs no Python. Used by build_standalone.bat.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

root = Path(SPECPATH).parent
datas = collect_data_files("idredact") + collect_data_files("sv_ttk")
# the OCR models only: rapidocr also has code for engines we do not ship
datas += collect_data_files("rapidocr", includes=["*.yaml", "**/*.yaml", "models/*.onnx"])
datas += copy_metadata("rapidocr")
binaries, hidden = [], ["rapidocr.inference_engine.onnxruntime"]
# spaCy finds its parts by name at run time, so nothing may be left out
for package in ("spacy", "spacy_legacy", "spacy_loggers", "thinc", "srsly", "blis", "cymem", "preshed", "murmurhash",
                "catalogue", "confection", "en_core_web_md"):
    d, b, h = collect_all(package, exclude_datas=["**/tests/**", "**/*.pyx", "**/*.pxd", "**/*.cpp", "**/*.hpp"],
                          filter_submodules=lambda name: ".tests" not in name)
    datas, binaries, hidden = datas + d, binaries + b, hidden + h

a = Analysis([str(root / "packaging" / "app.py")], pathex=[str(root / "src")], datas=datas, binaries=binaries,
             hiddenimports=hidden, excludes=["torch", "tensorflow", "paddle", "openvino", "cupy", "IPython", "matplotlib",
                                             "pandas", "pytest"])
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="ID Redactor", console=False, upx=False,
          icon=str(root / "src" / "idredact" / "data" / "icon.ico"))
COLLECT(exe, a.binaries, a.datas, name="ID Redactor", upx=False)

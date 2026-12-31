# -*- mode: python ; coding: utf-8 -*-
"""
Elzaine AI v0.0.4 — PyInstaller Onedir Spec (Fast Startup, Zero Bloat)
Fixed from v0.0.7: relative paths, no hardcoded drive letters, no Go/Rust/venv bloat.
"""

from pathlib import Path

ROOT = Path(SPECPATH)
ICON_PATH = ROOT / "ui" / "logo.ico"

EXCLUDED_MODULES = [
    "torch", "torchaudio", "torchvision", "tensorflow", "tensorboard",
    "scipy", "matplotlib", "pandas", "numpy", "cv2", "opencv", "sklearn",
    "streamlit", "notebook", "jupyter", "IPython", "tkinter",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "wx", "pytest", "sympy",
]

datas = [
    (str(ROOT / "ui"), "ui"),
    (str(ROOT / "core" / "catalog_data.json"), "core"),
    (str(ROOT / "core" / "calibration_sample.txt"), "core"),
]

# Bundle native llama.cpp binaries if placed in tools/llama-cpp/
llama_dir = ROOT / "tools" / "llama-cpp"
if llama_dir.is_dir():
    for item in sorted(llama_dir.rglob("*")):
        if item.is_file() and item.suffix.lower() in (".exe", ".dll", ".py"):
            rel_parent = item.relative_to(llama_dir).parent
            dest = str(Path("tools/llama-cpp") / rel_parent) if str(rel_parent) != "." else "tools/llama-cpp"
            datas.append((str(item), dest))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "sqlite3",
        "webview",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDED_MODULES,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ElzaineAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name="ElzaineAI",
)

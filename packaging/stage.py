"""Stage a clean Windows CPython installation or a relocatable Unix CPython."""
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
payload = root / "build" / "payload"
runtime = payload / "runtime"
base = Path(sys.base_prefix)
if runtime.exists():
    raise SystemExit("Use an empty build/payload/runtime for a clean build.")
runtime.mkdir(parents=True)
if sys.platform == "win32":
    for pattern in ("*.exe", "*.dll", "LICENSE.txt"):
        for item in base.glob(pattern):
            shutil.copy2(item, runtime)
    for name in ("DLLs", "Lib", "tcl"):
        shutil.copytree(base / name, runtime / name,
                        ignore=shutil.ignore_patterns("site-packages", "__pycache__", "test"))
    python = runtime / "python.exe"
    packages = runtime / "Lib" / "site-packages"
else:
    shutil.copytree(base, runtime, dirs_exist_ok=True, symlinks=True)
    python = runtime / "bin" / "python3"
    packages = runtime / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile",
                "--target", str(packages), "-r", str(root / "requirements.txt")], check=True)
for name in ("desktop.py", "streamlit_app.py", "dband_core.py"):
    shutil.copy2(root / name, payload)
subprocess.run([str(python), "-I", "-c", "import streamlit, numpy, pandas, matplotlib.pyplot"], check=True)

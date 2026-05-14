"""Populate a clean staged Windows runtime from validated installed distributions."""
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

root = Path(__file__).resolve().parents[1]
payload = root / "build/payload"
target = payload / "runtime/Lib/site-packages"
pending = [Requirement(line) for line in (root / "requirements.txt").read_text().splitlines()]
seen = set()
while pending:
    req = pending.pop()
    if req.marker and not req.marker.evaluate():
        continue
    dist = distribution(req.name)
    if dist.version not in req.specifier:
        raise RuntimeError(f"Installed {dist.version} does not satisfy {req}")
    key = canonicalize_name(req.name)
    if key in seen:
        continue
    seen.add(key)
    pending.extend(map(Requirement, dist.requires or []))
    for relative in dist.files or []:
        if ".." in relative.parts or relative.is_absolute() or "__pycache__" in relative.parts:
            continue
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dist.locate_file(relative), dest)
for file in ("desktop.py", "dband_core.py", "streamlit_app.py"):
    shutil.copy2(root / file, payload)
print(f"Staged {len(seen)} distributions with {sys.version.split()[0]}")

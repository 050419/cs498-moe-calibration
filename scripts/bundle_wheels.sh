#!/usr/bin/env bash
# Optional dependency archive. Run on the same OS, architecture and Python as the grader.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt
python -m pip install --dry-run --ignore-installed --no-index --find-links wheelhouse -r requirements.txt
python - <<'PY'
from pathlib import Path
import zipfile
root = Path.cwd()
dest = root.parent / (root.name + "-with-wheels.zip")
with zipfile.ZipFile(dest, "x", allowZip64=True) as z:
    for folder in ["configs","diagnostics","moe_calib","results","scripts","tests","wheelhouse","."]:
        for p in sorted(Path(folder).iterdir()):
            if p.is_file() and (p.suffix in {".py",".sh",".whl",".md",".csv",".json"} or
                                p.name in {".gitignore","requirements.txt"}):
                if folder=="wheelhouse" and p.suffix!=".whl":
                    continue
                z.write(p,root.name+"/"+str(p),compress_type=zipfile.ZIP_STORED if p.suffix==".whl" else zipfile.ZIP_DEFLATED)
print(dest)
PY

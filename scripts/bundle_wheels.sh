#!/usr/bin/env bash
# Build the two submission archives outside the repository:
#   <DEST>/cs498-moe-calibration-source.zip              source, results, tests, README (offline reproduction)
#   <DEST>/cs498-moe-calibration-with-dependencies.zip   the same plus wheelhouse/ and DEPENDENCIES.md
#
#   bash scripts/bundle_wheels.sh [DEST]          # DEST defaults to the parent of the repository
#   SOURCE_ONLY=1 bash scripts/bundle_wheels.sh   # only the source archive (no network)
#   SKIP_DOWNLOAD=1 bash scripts/bundle_wheels.sh # reuse an existing wheelhouse/
#
# The wheelhouse is built for the documented platform: CPython 3.13, Linux x86_64 (manylinux), PyTorch 2.11.0 with
# CUDA 12.8 runtime wheels. Run it with that interpreter and network access. It installs the wheelhouse into a
# clean temporary virtual environment with --no-index, runs pip check, and records versions and SHA-256 checksums.
# Archive members come from `git ls-files` (tracked and untracked, minus .gitignore), so caches, runs, venvs,
# smoke outputs, wheels of other builds and ZIP files are never included. The report source/PDF is excluded: it is
# submitted separately.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
NAME=cs498-moe-calibration
DEST=$(realpath -m "${1:-$ROOT/..}")
PY=${PY:-python3}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
case "$DEST/" in "$ROOT"/*) echo "DEST must be outside the repository" >&2; exit 2;; esac
mkdir -p "$DEST"

"$PY" - <<'PY'
import platform, sys
ok = sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13) and platform.system() == "Linux" \
    and platform.machine() == "x86_64"
print(f"interpreter: {platform.python_implementation()} {platform.python_version()} {platform.system()} {platform.machine()}")
if not ok:
    sys.exit("bundle_wheels.sh: the documented platform is CPython 3.13 on Linux x86_64; set PY to such an interpreter")
PY

if [[ -z "${SOURCE_ONLY:-}" ]]; then
    if [[ -z "${SKIP_DOWNLOAD:-}" ]]; then
        mkdir -p wheelhouse
        # PyTorch from the CUDA 12.8 index first; its NVIDIA runtime dependencies and every other package from PyPI.
        "$PY" -m pip download --only-binary=:all: --dest wheelhouse --index-url "$TORCH_INDEX" \
            "torch==$(grep -E '^torch==' requirements.txt | cut -d= -f3)"
        "$PY" -m pip download --only-binary=:all: --dest wheelhouse --find-links wheelhouse -r requirements.txt
    fi
    # Clean, offline installation test.
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"' EXIT
    "$PY" -m venv "$TMP/venv"
    "$TMP/venv/bin/python" -m pip install --quiet --no-index --find-links wheelhouse -r requirements.txt
    "$TMP/venv/bin/python" -m pip check
    "$TMP/venv/bin/python" - "$ROOT" <<'PY'
import hashlib, importlib.metadata as md, platform, sys
from pathlib import Path
import torch
root = Path(sys.argv[1])
wh = sorted((root / "wheelhouse").glob("*.whl"))
assert torch.__version__.endswith("+cu128") and torch.version.cuda == "12.8", (torch.__version__, torch.version.cuda)
installed = sorted((d.metadata["Name"], d.version) for d in md.distributions())
unused = [w.name for w in wh if not any(w.name.lower().startswith(n.lower().replace("-", "_") + "-")
                                        for n, _ in installed)]
assert not unused, f"wheels not installed by requirements.txt: {unused}"
lines = []
for w in wh:
    h = hashlib.sha256(w.read_bytes()).hexdigest()
    lines.append(f"{h}  {w.name}")
(root / "wheelhouse" / "SHA256SUMS").write_text("\n".join(lines) + "\n")
size = sum(w.stat().st_size for w in wh)
doc = f"""# Python dependencies bundled in `wheelhouse/`

| Item | Value |
|---|---|
| Python | CPython {platform.python_version()} (wheels are tagged cp313; pure-Python wheels are py3) |
| Operating system | Linux, glibc-based (manylinux 2.28 or newer for PyTorch) |
| Architecture | x86_64 |
| PyTorch | {torch.__version__} (CUDA {torch.version.cuda} build; cuDNN {torch.backends.cudnn.version()}) |
| CUDA | runtime libraries are the `nvidia-*-cu12` wheels below; the GPU experiments need an NVIDIA driver that supports CUDA 12.8. CPU tests and `reproduce.py` need no GPU or driver |
| Wheels | {len(wh)} files, {size / 1e9:.2f} GB; SHA-256 checksums in `wheelhouse/SHA256SUMS` |

Offline installation (no network):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
python -m pip check
```

Not bundled (see README.md, *External resources*): the NVIDIA driver, the pretrained model checkpoint and the
C4 / WikiText-2 corpora. Reproducing the reported numbers (`python3 -I -S reproduce.py`) needs none of them.

## Installed distributions

| Package | Version |
|---|---|
""" + "\n".join(f"| {n} | {v} |" for n, v in installed if n not in ("pip",)) + "\n"
(root / "DEPENDENCIES.md").write_text(doc)
print(f"wheelhouse verified: {len(wh)} wheels, {size / 1e9:.2f} GB, torch {torch.__version__}")
PY
fi

"$PY" - "$ROOT" "$DEST" "$NAME" "${SOURCE_ONLY:-}" <<'PY'
import os, subprocess, sys, zipfile
from pathlib import Path
root, dest, name, source_only = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], bool(sys.argv[4])
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root,
                       check=True, capture_output=True).stdout.decode().split("\0")
skip_names = {"CS498_Final_Report_Revised.tex", "CS498_Final_Report_Revised.pdf"}
files = sorted(f for f in files if f and (root / f).is_file() and not (root / f).is_symlink()
               and Path(f).name not in skip_names and not f.endswith((".zip", ".pyc"))
               and "__pycache__" not in f and not f.startswith(("cache/", "wheelhouse/", "smoke")))

def build(path, extra):
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for f in files + extra:
            p = root / f
            stored = f.endswith(".whl")
            z.write(p, f"{name}/{f}", compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    os.replace(tmp, path)
    print(f"{path}  {path.stat().st_size} bytes  {len(files) + len(extra)} files")

build(dest / f"{name}-source.zip", [])
if not source_only:
    wheels = sorted(f"wheelhouse/{w.name}" for w in (root / "wheelhouse").glob("*.whl"))
    build(dest / f"{name}-with-dependencies.zip", ["DEPENDENCIES.md", "wheelhouse/SHA256SUMS"] + wheels)
PY

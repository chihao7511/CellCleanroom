"""Copy input snapshots and the unchanged matcher into this workstream; verify hashes. Read-only on sources."""
import json, shutil, sys
from common import *

(DATA / "inputs").mkdir(parents=True, exist_ok=True)
mdir = ROOT / "scripts/matcher_frozen/cellcleanroom"
mdir.mkdir(parents=True, exist_ok=True)
out = {"created_utc": utcnow(), "inputs": [], "matcher": []}
for name, src in INPUT_SOURCES.items():
    dst = DATA / "inputs" / name
    if not dst.exists():
        shutil.copyfile(src, dst)
    assert sha256_file(src) == sha256_file(dst)
    out["inputs"].append({"name": name, "source": str(src), "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
for name, src in MATCHER_SOURCES.items():
    dst = mdir / name
    if not dst.exists():
        shutil.copyfile(src, dst)
    digest = sha256_file(dst)
    if digest != MATCHER_SHA[name] or sha256_file(src) != MATCHER_SHA[name]:
        sys.exit(f"MATCHER HASH MISMATCH {name}: {digest}")
    out["matcher"].append({"name": name, "source": str(src), "sha256": digest})
init = mdir / "__init__.py"
if not init.exists():
    init.write_text("")  # empty package marker; the three matcher modules are byte-identical copies
(DATA / "INPUT_MANIFEST.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))

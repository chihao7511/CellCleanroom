"""Package the inspected working figures, keeping transient files outside the manifest."""
import json
import platform
import zipfile

import matplotlib
import numpy
import pandas
import pymupdf
from PIL import __version__ as pil_version

from sources import HERE, sha, record
from verify import tests

tests()
folders=("panels","composites","preview","source_data")
paths=[p for folder in folders for p in (HERE/folder).rglob("*") if p.is_file()]
paths.extend(HERE/name for name in ("build.py","sources.py","verify.py","package.py","render_svg.cjs",
             "README.md","PLAN.md","LEGENDS.md","PANEL_MAP.csv","SOURCE_DATA_INDEX.csv","SOURCE_BINDINGS.json","RENDER_QA.json"))
entries={str(p.relative_to(HERE)):sha(p) for p in sorted(paths)}
record(HERE/"COMPLETE.json",dict(status="FIGURES_3_8_SCOPED_WORKING_HANDOFF",source="Submitted v8, not an asserted publication",
       width_mm=180,height_mm=250,editable_panels=18,physical_composites=2,portal_drawing_streams_bound=18,
       byte_preserved_panels=["8b","8c","8d","8e","8f"],model_runs=0,scientific_status="Historical Ganier HOLD",
       human_visual_approval=False,submission_ready=False,
       versions=dict(python=platform.python_version(),matplotlib=matplotlib.__version__,numpy=numpy.__version__,
       pandas=pandas.__version__,pymupdf=pymupdf.__version__,pillow=pil_version),files=entries))
files=[HERE/p for p in entries]+[HERE/"COMPLETE.json"]
archive=HERE/"fig38_retained_v1.zip"
with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:
        info=zipfile.ZipInfo("fig38_retained_v1/"+str(p.relative_to(HERE)),date_time=(2026,11,4,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,p.read_bytes())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)
    for p in files:
        assert z.read("fig38_retained_v1/"+str(p.relative_to(HERE)))==p.read_bytes()
print("files",len(files),"COMPLETE SHA256",sha(HERE/"COMPLETE.json"),"ZIP SHA256",sha(archive))

"""Verify final artifact bytes, drawing semantics and retained source bindings, without plotting."""
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf as fitz
from PIL import Image

from sources import HERE, ROOT, MASTER, SD, T, N, SP, GAN, M, sha, record


def inspect_pdf(p):
    with fitz.open(p) as d:
        assert len(d)==1
        page=d[0]
        spans=[s for b in page.get_text("dict")["blocks"] for l in b.get("lines",[]) for s in l["spans"] if s["text"].strip()]
        assert spans and min(s["size"] for s in spans)>6.99,p
        assert not page.get_images(full=True),p
        assert all(d.extract_font(f[0])[3] for f in page.get_fonts(full=True)),p
        bounds=page.rect+(-.1,-.1,.1,.1)
        assert all(bounds.contains(fitz.Rect(s["bbox"])) for s in spans),p
        return dict(width_mm=round(page.rect.width*25.4/72,3),height_mm=round(page.rect.height*25.4/72,3),
                    min_font_pt=round(min(s["size"] for s in spans),3),text_spans=len(spans),
                    embedded_fonts=True,embedded_images=0),page.get_text()


def svg_labels(p):
    root=ET.parse(p).getroot()
    ids=[n.get("id") for n in root.iter() if n.get("id")]
    assert len(ids)==len(set(ids)),p
    names=set(ids)
    for n in root.iter():
        assert not n.tag.endswith("}image")
        for k,v in n.attrib.items():
            for h in re.findall(r"url\(#([^)]+)\)",v): assert h in names,(p,h)
            if k.endswith("href") and v.startswith("#"): assert v[1:] in names,(p,v)
    txt=["".join(n.itertext()) for n in root.iter() if n.tag.endswith("}text")]
    assert len(txt)>8,p
    return txt


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(name):
    return pd.read_csv(SD/(name+".csv"))


def tests():
    original=json.loads((HERE/"SOURCE_BINDINGS.json").read_text())
    for p,h in original["workspace_files"].items(): assert sha(ROOT/p)==h,p
    panels, QA, texts={}, {}, {}
    seen=[]
    for num,letters in [(3,"abcdefghij"),(8,"abcdefgh")]:
        fig=f"Figure{num:02}"
        comp=HERE/"composites"/(fig+".pdf")
        QA[fig],_=inspect_pdf(comp)
        assert (QA[fig]["width_mm"],QA[fig]["height_mm"])==(180.,250.)
        svg_labels(comp.with_suffix(".svg"))
        with fitz.open(comp) as doc:
            streams={doc.xref_stream(x[0]) for x in doc[0].get_xobjects()}
            for dpi in (120,300):
                pix=doc[0].get_pixmap(dpi=dpi)
                exported=Image.open(HERE/"preview"/f"{fig}_{dpi}dpi.png").convert("RGB")
                assert (pix.width,pix.height)==exported.size and pix.samples==exported.tobytes(),fig
            pdf=Image.open(HERE/"preview"/f"{fig}_120dpi.png").convert("RGB")
            svg=Image.open(HERE/"preview"/f"{fig}_svg_120dpi.png").convert("RGB")
            assert svg.size==pdf.size
            diff=np.abs(np.array(pdf,dtype=np.int16)-np.array(svg,dtype=np.int16))
            QA[fig]["mean_abs_PDF_SVG_channel_difference_0_255"]=round(float(diff.mean()),3)
            assert diff.mean()<12
        layout=json.loads((MASTER/fig/"layout.json").read_text())
        for l in letters:
            k=str(num)+l
            folder=HERE/"panels"/fig
            old=MASTER/fig/"panels"
            p=folder/(l+".pdf")
            QA[k],texts[k]=inspect_pdf(p)
            with fitz.open(p) as d: assert d[0].read_contents() in streams,k
            labels=svg_labels(p.with_suffix(".svg"))
            seen.append(k)
            if num==3 and l in "bcdefghi":
                assert "Source ID index" in labels and "Donor index" not in labels
            if num==8 and l in "bcdef":
                assert all(sha(folder/(l+"."+ext))==sha(old/(l+"."+ext)) for ext in ("pdf","svg"))
            x,y,w,h=layout[l]
            assert (QA[k]["width_mm"],QA[k]["height_mm"])==(w,h) and x+w<=180 and y+h<=250
            panels[k]=dict(submitted_panel=k,new_panel=k,submitted_portal_pdf=str((Path("portal_originals_20261102")/(fig+".pdf"))),
                portal_panel_drawing_sha256=original["matched_panel_stream_sha256"][k],
                original_panel_pdf_sha256=sha(old/(l+".pdf")),new_pdf=f"panels/{fig}/{l}.pdf",new_pdf_sha256=sha(p),
                new_svg=f"panels/{fig}/{l}.svg",new_svg_sha256=sha(p.with_suffix(".svg")))
    for k in ("8a","8h"):
        assert "Ganier" not in texts[k] and "Skin ref." not in texts[k] and "TS skin" in texts[k]
    assert "6/8" in texts["3j"] and "5/35" in texts["8g"] and "Ganier" in texts["3f"]
    m=table("8a_retained_metric_contrast")
    toks=texts["8a"].splitlines()
    assert [s for s in toks if "/" in s]==list(dict.fromkeys(N[t]+" / "+M[method] for t,method in zip(m.task,m.method)))
    assert [s for s in toks if re.fullmatch(r"-?\d+\.\d",s)]==[f"{v:.1f}" for v in m.accuracy_minus_macro_pp]
    saved_artists={}
    for l in "cdef":
        path=MASTER/"Figure08/qa"/(l+"_data.json")
        saved_artists[l]=(sha(path),json.loads(path.read_text())["artists"][0])
    def heights(l):
        return [max(x[1] for x in p["data_vertices"]) for p in saved_artists[l][1]["patches"]]
    tc=table("8c_TS_accuracy_denominators").set_index(["method","split"])
    assert np.allclose(heights("c"),[tc.loc[(m,s),"closed_minus_all_pp"] for m in M for s in SP],rtol=0,atol=1e-10)
    d=table("8d_TS_excluded_by_label")
    assert np.array_equal(saved_artists["d"][1]["collections"][0]["values"],d[SP].values)
    e=table("8e_pancreas_expression").set_index(["split","group"]).accuracy
    assert np.allclose(heights("e"),[100*e.loc[(s,g)] for s in SP[1:] for g in sorted(e.index.get_level_values("group").unique())],
                       rtol=0,atol=1e-9)
    f=table("8f_TS_label_support").pivot(index="label",columns="group",values="support")
    expected=f.apply(lambda col: col.map({"seen_in_training":1,"unseen_in_training":2,"absent_from_test":0}))
    assert np.array_equal(saved_artists["f"][1]["collections"][0]["values"],expected.values)
    assert all(str(v) in texts["8b"].splitlines() for v in table("8b_TS_excluded_occurrences").omitted_occurrences)
    for k,l in zip(T,"bcdefghi"):
        enc="3"+l
        panels[enc].update(disposition="RETAIN_METADATA_RELABEL_ID_AXIS",source_data="3b_i_recorded_occupancy.csv",
            selected_rows="task="+k,description="Original matrix, order and common 0-4 scale. Source identifiers, not people."
            +(" Ganier archival, no results." if k==GAN else ""))
    details={
        "3a":("RETAIN_METADATA_RELABEL","3a_ranked_manifest_labels.csv","all eight manifests","Unchanged curves; Ganier explicitly archival."),
        "3j":("RETAIN_HISTORICAL_ELIGIBILITY","3j_8g_manifest_coverage.csv; context_group_overlap.csv","all eight, overlap cross-check seven only","Historical Ganier 6/8 shown hatched; retained sites checked against group-fold audit. Color scale for b-i."),
        "8a":("RECOMPUTE_RETAINED; SUPPRESS_FIVE_ROWS","8a_retained_metric_contrast.csv; underlying_retained_folds.csv","23 task-method pairs x three splits","Equal-fold accuracy minus macro recall. No Ganier or legacy X."),
        "8b":("PRESERVE_VECTOR_BYTES","8b_TS_excluded_occurrences.csv","TS skin; one mask per split","Counts of excluded prediction occurrences, not distinct cell types."),
        "8c":("PRESERVE_VECTOR_BYTES","8c_TS_accuracy_denominators.csv","TS skin; five methods x three splits","Equal-fold closed minus all-test accuracy."),
        "8d":("PRESERVE_VECTOR_BYTES","8d_TS_excluded_by_label.csv","TS skin; expression mask","Label by split counts, no multiplication by number of methods."),
        "8e":("PRESERVE_VECTOR_BYTES","8e_pancreas_expression.csv; context_group_overlap.csv","pancreas; expression","Four identical donor-ID/group partitions and scores, not two validations."),
        "8f":("PRESERVE_VECTOR_BYTES","8f_TS_label_support.csv","TS skin; four recorded groups x 25 labels","Training/test support; 25 excluded group-holdout occurrences, not 25 absent types."),
        "8g":("RETAIN_HISTORICAL_ELIGIBILITY","3j_8g_manifest_coverage.csv","all eight, historical coverage for Ganier","Eligible/recorded ID groups, including archive-only 5/35; not 35 independent people."),
        "8h":("RECOMPUTE_RETAINED; SUPPRESS_ONE_PAIR","8h_expression_gaps.csv; underlying_retained_folds.csv","seven retained expression tasks","Within metric: equally weighted random minus group. Suppress Ganier pair, not TS skin.")
    }
    for k,(action,src,where,desc) in details.items():
        panels[k].update(disposition=action,source_data=src,selected_rows=where,description=desc)
    write_csv(HERE/"PANEL_MAP.csv",[panels[k] for k in seen])
    write_csv(HERE/"SOURCE_DATA_INDEX.csv",[dict(file=p.name,sha256=sha(p),rows=len(pd.read_csv(p)),
               used_by=";".join(k for k in seen if p.name in panels[k]["source_data"].split("; ")))
               for p in sorted(SD.glob("*.csv"))])
    inspected={"Figure03_120dpi.png":"ff60ab355db16fdf396ebe0a1c038a9ce6d029e05f57a5f67094104e3160c0db",
               "Figure03_svg_120dpi.png":"ad2d9e228e4543d8366bde556fdc0f9b4ac71b032f05848a4dbfbf8d8ffbcb33",
               "Figure08_120dpi.png":"c5cdd4ed4884a19ba32cd81b26f09ae865c10a221288cbad23267fbfe750b306",
               "Figure08_svg_120dpi.png":"3b63731abde3e944a204906529ba8e6534680a65560f1aeb90d1c3591fc3a026"}
    assert inspected=={p.name:sha(p) for p in (HERE/"preview").glob("*120dpi.png")},"Changed render: inspect again."
    record(HERE/"RENDER_QA.json",dict(status="WORKING_FIGURES_TECHNICAL_AND_AGENT_VISUAL_CHECK",
           inspected_panels=seen,manual_by_human=False,submission_ready=False,
           inspected_exact_render_hashes=inspected,
           visual_observations={"Figure03":"At 180 mm width (120 dpi), all eight row-ID axes and task labels are readable. Ganier is a dashed curve, an archive-labeled matrix and a hatched 6/8 bar. The TS skin matrix and its 4/4 bar are separate. The fraction labels and shared scale do not overlap.",
           "Figure08":"At the same width, 23 three-number heatmap rows fit. The TS support key, four group labels, 5/35 archive fraction, seven paired segments and method keys are visible without clipping. Panel c retains its submitted whitespace above the key.",
           "SVG":"Independently rendered editable SVGs retain all marks and text. Renderer/font metrics differ slightly from the PDF; the PDF is the physical-size master."},
           numeric_checks={"equal_fold_metrics_vs_v8":original["max_equal_fold_absolute_error_vs_submitted_v8"],
           "all_69_printed_8a_values_and_their_order_checked":True,"retained_8b_occurrences_checked":True,
           "reused_8c_to_8f_saved_data_space_artist_values_reconciled":True,
           "original_artist_files":{k:v[0] for k,v in saved_artists.items()}},pdfs=QA))


if __name__=="__main__":
    tests()

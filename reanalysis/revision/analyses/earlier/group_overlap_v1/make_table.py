"""Editable three-rule table, populated from the independently verified counts."""
import csv
import hashlib
import json
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"run01"
NAMES = {"b_cell":"B-cell subtypes","myeloid":"Myeloid subtypes","t_innate":"T and innate subtypes",
         "tabula_sapiens_endothelium_warning":"Endothelium (Tabula Sapiens)",
         "tabula_sapiens_skin":"Skin (Tabula Sapiens)","gse84133_pancreas_donor_buffer":"Pancreas",
         "plasma_b_gi_secondary_control":"Gastrointestinal plasma and B cells"}


def main():
    d=json.loads((DATA/"COMPLETE.json").read_bytes())
    sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    assert sha(DATA/"COMPLETE.json")==json.loads((DATA/"INDEPENDENT_REPLAY.json").read_bytes())["complete_sha256"]
    assert sha(DATA/"per_task.csv")==d["outputs"]["per_task.csv"]
    rows=list(csv.DictReader((DATA/"per_task.csv").open()))
    f=ROOT/"Donor_overlap_in_group_holdouts.docx"
    assert not f.exists() or sha(f)=="760d458dc5fdf84f3a1d71f9ef4c2fefd0a133825b0cbb2d81132da0d8978374"
    assert {r["task"] for r in rows}==set(NAMES)
    doc=Document()
    section=doc.sections[0]
    section.left_margin=section.right_margin=Inches(.8)
    section.top_margin=Inches(.85)
    body=doc.styles["Normal"]
    body.font.name="Arial"
    body.font.size=Pt(10)
    title=doc.add_paragraph(style="Title")
    for border in doc.styles["Title"]._element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)
    run=title.add_run("Donor overlap in held-out tissue and site groups")
    run.font.name="Arial"
    run.font.size=Pt(18)
    run.font.bold=True
    run.font.color.rgb=RGBColor(0,0,0)
    doc.add_paragraph("Test cells from a withheld tissue can belong to donors represented elsewhere in training. The table distinguishes that setting from a donor holdout across seven annotation tasks.")
    table=doc.add_table(rows=1,cols=5)
    table.alignment=WD_TABLE_ALIGNMENT.CENTER
    table.autofit=False
    widths=[2.1,1.05,.95,.95,1.85]
    for col,size in zip(table.columns,widths):
        col.width=Inches(size)
    def line(cell,edge):
        tc=cell._tc.get_or_add_tcPr()
        b=tc.find(qn("w:tcBorders"))
        if b is None:
            b=OxmlElement("w:tcBorders")
            tc.append(b)
        x=OxmlElement("w:"+edge)
        for k,v in {"val":"single","sz":"6","color":"000000"}.items():
            x.set(qn("w:"+k),v)
        b.append(x)
    def fill(cells,vals,header=False,last=False):
        for i,(cell,value) in enumerate(zip(cells,vals)):
            cell.width=Inches(widths[i])
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.BOTTOM if header else WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]
            if i:
                p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before=Pt(5)
            p.paragraph_format.space_after=Pt(5)
            run=p.add_run(value)
            run.bold=header
            if header:
                line(cell,"top")
            if header or last:
                line(cell,"bottom")
    fill(table.rows[0].cells,["Task","Groups tested / listed","All test cells","Scored cells","Scored cells with a donor ID in training, n (%)"],True)
    for i,row in enumerate(rows):
        vals=[NAMES[row["task"]],f'{row["retained_group_folds"]} / {row["recorded_groups"]}',
              f'{int(row["test_cells"]):,}',f'{int(row["scored_cells"]):,}',
              f'{int(row["scored_with_training_donor_id"]):,} ({float(row["pct_scored_with_training_donor_id"]):.1f})']
        fill(table.add_row().cells,vals,last=i==len(rows)-1)
    note=doc.add_paragraph()
    note.paragraph_format.space_before=Pt(9)
    note.add_run("Denominators. ").bold=True
    note.add_run("Scored cells have a label present in the corresponding training fold. Percentages use those scored cells, not all cells in the atlas. Group means the source tissue or site value, except in the pancreas, where it coincides with donor/sample ID. The separate Ganier epithelial reference is excluded.")
    doc.core_properties.author=""
    doc.core_properties.title="Donor overlap in held-out tissue and site groups"
    doc.save(f)
    reread=Document(f)
    assert len(reread.tables)==1 and len(reread.tables[0].rows)==8
    assert [r.cells[-1].text for r in reread.tables[0].rows[1:]]==[r.cells[-1].text for r in table.rows[1:]]
    print(f)


if __name__=="__main__":
    main()

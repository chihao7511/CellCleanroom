"""Working vector masters. No prediction, manifest or model pipeline is executed."""
import ast
import json
import os
import shutil
import string
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".mpl"))
os.environ.setdefault("SOURCE_DATE_EPOCH","1793664000")
sys.dont_write_bytecode=True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf as fitz
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D

from sources import GEN, MASTER, T, N, GAN, M, SP, PA, prepare, sha, record

MM=72/25.4
INK="#263238"
GRID="#E0E5E7"
SC=["#3667B0","#B58A28","#806799"]
TC=["#3667B0","#D5654D","#319477","#806799","#B58A28","#087F8C","#C25C8B","#596875"]
SEQ=LinearSegmentedColormap.from_list("counts",["#F5F8F8","#8CCAC2","#087F8C","#163A49"])
DIV=LinearSegmentedColormap.from_list("contrast",["#3667B0","#DCE8F2","#FAFAF8","#F0CDC4","#C7503D"])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"axes.labelsize":7,"xtick.labelsize":7,
    "ytick.labelsize":7,"legend.fontsize":7,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,
    "ytick.color":INK,"axes.linewidth":.5,"svg.fonttype":"none","pdf.fonttype":42,"svg.hashsalt":"fig38_retained_v1"})


def extracted_functions(env):
    # Use only the submitted plotting expressions, not their pipeline or output manager.
    selected={"sub","plain","leg","heat","figure3"}
    path=GEN/"build_remaining.py"
    nodes=[x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name in selected]
    assert {x.name for x in nodes}==selected
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),env)
    return env


class Panels:
    def __init__(self,number,title=""):
        self.num=number
        self.fig=f"Figure{number:02d}"
        self.out=HERE/"panels"/self.fig
        self.out.mkdir(parents=True,exist_ok=True)
        self.layout=json.loads((MASTER/self.fig/"layout.json").read_text())

    def panel(self,l,title,*unused):
        _,_,w,h=self.layout[l]
        if self.num==3:
            title={"a":"Label abundance in the original manifests","f":"Ganier skin (archive)",
                   "j":"Eligible groups in the original design"}.get(l,title)
        fig=plt.figure(figsize=(w/25.4,h/25.4))
        fig.text(1/w,1-3/h,l,fontsize=11,weight="bold",va="center")
        fig.text(7/w,1-3/h,title,fontsize=8,weight="bold",va="center")
        return fig

    def ax(self,fig,left=12,top=9,right=3,bottom=10):
        w,h=fig.get_size_inches()*25.4
        return fig.add_axes([left/w,bottom/h,(w-left-right)/w,(h-top-bottom)/h])

    def save(self,fig,l):
        if self.num==3:
            ax=fig.axes[0]
            if l in "bcdefghi":
                ax.set_ylabel("Source ID index")
            elif l=="j":
                ax.set_xticks(np.arange(8),["B cell","Myeloid","T / innate","Pancreas","Ganier\n(archive)",
                                           "GI","TS skin","TS\nendothelium"])
                ax.tick_params(axis="x",labelrotation=0)
                ax.set_ylabel("Eligible groups (%)")
                mark_archive(ax.patches[4])
            elif l=="a":
                ax.get_lines()[4].set_linestyle("--")
                h,n=ax.get_legend_handles_labels()
                ax.legend(h,n,loc="upper left",bbox_to_anchor=(1.02,1.10),frameon=False,
                          handlelength=1.6,handletextpad=.4,labelspacing=.30)
        for ext in ["pdf","svg"]:
            fig.savefig(self.out/(l+"."+ext),facecolor="white")
        plt.close(fig)

    def finish(self,height):
        compose(self.num,self.layout)


def mark_archive(patch):
    patch.set_facecolor("#F4F3F0")
    patch.set_edgecolor("#685E4D")
    patch.set_hatch("////")
    patch.set_linewidth(.65)


def compose(num,layout):
    name=f"Figure{num:02d}"
    comp=HERE/"composites"
    prev=HERE/"preview"
    for p in (comp,prev): p.mkdir(exist_ok=True)
    directory=HERE/"panels"/name
    root=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"180mm","height":"250mm",
                           "viewBox":f"0 0 {180*MM} {250*MM}"})
    ET.SubElement(root,"rect",{"width":"100%","height":"100%","fill":"white"})
    with fitz.open() as doc:
        page=doc.new_page(width=180*MM,height=250*MM)
        for l,(x,y,w,h) in layout.items():
            with fitz.open(directory/(l+".pdf")) as panel:
                assert abs(panel[0].rect.width-w*MM)<.01 and abs(panel[0].rect.height-h*MM)<.01
                page.show_pdf_page(fitz.Rect(x*MM,y*MM,(x+w)*MM,(y+h)*MM),panel,0)
            child=ET.parse(directory/(l+".svg")).getroot()
            ids={n.get("id"):l+"_"+n.get("id") for n in child.iter() if n.get("id")}
            for n in child.iter():
                for k,v in list(n.attrib.items()):
                    if k=="id": n.set(k,ids[v])
                    elif v.startswith("#") and v[1:] in ids: n.set(k,"#"+ids[v[1:]])
                    elif "url(#" in v:
                        import re
                        n.set(k,re.sub(r"url\(#([^)]+)\)",lambda m:"url(#"+ids[m[1]]+")",v))
            g=ET.SubElement(root,"g",{"id":name+"_"+l,"transform":f"translate({x*MM} {y*MM})"})
            g.extend(list(child))
        doc.save(comp/(name+".pdf"),garbage=4,deflate=True,no_new_id=True)
        ET.ElementTree(root).write(comp/(name+".svg"),encoding="utf-8",xml_declaration=True)
    # Always rasterize the saved PDF, not the in-memory artist or an older PNG.
    with fitz.open(comp/(name+".pdf")) as doc:
        doc[0].get_pixmap(dpi=120).save(prev/(name+"_120dpi.png"))
        doc[0].get_pixmap(dpi=300).save(prev/(name+"_300dpi.png"))


def figure8(v,df,gaps,c):
    q=Panels(8)
    for l in "bcdef":
        for ext in ["pdf","svg"]:
            src=MASTER/q.fig/"panels"/(l+"."+ext)
            dst=q.out/src.name
            shutil.copyfile(src,dst)
            assert sha(dst)==sha(src)
    fig=q.panel("a","Accuracy minus macro recall (pp)")
    ax=q.ax(fig,left=34,right=2,top=9,bottom=9)
    pairs=list(df[["task","method"]].drop_duplicates().itertuples(index=False,name=None))
    full=df.set_index(["task","method","split"]).accuracy_minus_macro_pp
    arr=[[full.loc[(t,m,s)] for s in SP] for t,m in pairs]
    v["heat"](ax,arr,[N[t]+" / "+M[m] for t,m in pairs],PA,limit=45)
    q.save(fig,"a")
    fig=q.panel("g","Coverage of recorded IDs")
    ax=q.ax(fig,left=28,right=4,top=8,bottom=10)
    den=c.recorded_ids.to_numpy()
    n=c.eligible_id_groups.to_numpy()
    yy=np.arange(len(T))
    ax.barh(yy,100,color="#EDF0F2",height=.65)
    bars=ax.barh(yy,100*n/den,color="#087F8C",height=.65)
    mark_archive(bars[4])
    for i,(num,dd) in enumerate(zip(n,den)):
        ax.text(102,i,f"{num}/{dd}",va="center",fontsize=7)
    ax.set(yticks=yy,yticklabels=[N[t] for t in T],xlim=(0,131),xticks=[0,50,100],
           xlabel="Eligible ID groups (%)")
    ax.invert_yaxis()
    v["plain"](ax,None)
    q.save(fig,"g")
    fig=q.panel("h","Random minus group holdout")
    ax=q.ax(fig,left=28,right=5,top=14,bottom=10)
    for i,r in enumerate(gaps.itertuples()):
        vals=[r.accuracy_gap_pp,r.macro_recall_gap_pp]
        ax.plot(vals,[i,i],color="#9BA8AF",lw=1.1)
        for val,marker,col in zip(vals,["o","|"],[SC[0],"#D5654D"]):
            ax.plot(val,i,marker=marker,color=col,ms=3.4 if marker=="o" else 6,mew=1.2)
    ax.axvline(0,color="#777F89",ls=":",lw=.65)
    ax.set(yticks=range(len(gaps)),yticklabels=[N[t] for t in gaps.task],xlim=(-12,24),xticks=[-10,0,10,20],
           xlabel="Random - Group (pp)")
    ax.invert_yaxis()
    v["plain"](ax,"x")
    v["leg"](ax,handles=[Line2D([],[],marker=m,color=col,ls="none",ms=4 if m=="o" else 6)
                         for m,col in zip(["o","|"],[SC[0],"#D5654D"])],labels=["Accuracy","Macro recall"],
             loc="lower left",bbox_to_anchor=(-.02,1.01),ncol=2)
    q.save(fig,"h")
    q.finish(250)


def main():
    data,metrics,gaps,cohorts=prepare()
    env=extracted_functions(dict(globals(),Figure=Panels,TASKS=T,NAMES=N,D=data,C=data["cohorts"].set_index("task")))
    env["figure3"]()
    if "--fig3-only" not in sys.argv:
        figure8(env,metrics,gaps,cohorts)


if __name__=="__main__":
    main()

"""Reproduce Figure 1 from audited TGSG interfaces; no data or model execution.

Run: python scripts/build_framework_figure.py --output-dir NEW_DIRECTORY
Requires Matplotlib. Outputs only fig_framework.pdf and fig_framework.png.
"""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", required=True, type=Path)
OUT = parser.parse_args().output_dir
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
fig = plt.figure(figsize=(6.6, 5.4))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
ax.set_xlim(0, 22)
ax.set_ylim(0, 18)
ax.axis("off")
texts = []
boxed_texts = []

def label(x, y, s, size=8.2, weight="normal", ha="center"):
    t = ax.text(x, y, s, fontsize=size, fontweight=weight,
                ha=ha, va="center", linespacing=1.35, color="black")
    texts.append(t)
    return t

def box(x, y, w, h, s, trainable=False, size=8.2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="0.91" if trainable else "white",
                           edgecolor="black", linewidth=1.15 if trainable else 0.85))
    t = label(x+w/2, y+h/2, s, size=size)
    boxed_texts.append((t, x, y, w, h))
    return t

def arrow(points, dashed=False):
    if len(points)>2:
        ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]],
                color="black", lw=0.8, ls=(0,(3,2)) if dashed else "-")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
        mutation_scale=7.5, linewidth=0.8, color="black",
        linestyle=(0,(3,2)) if dashed else "-", shrinkA=0, shrinkB=1))

# Representation and classifier path (single-sample dimensions).
box(.25,12.55,2.4,2.5,"Sonar\nimage $x$\n$1\\times96\\times96$")
box(3.15,12.55,2.7,2.5,"Fixed Sym4\nDWT: 1 level\nsymmetric",size=8.0)
ax.add_patch(Rectangle((6.45,11.8),3.45,4.0,facecolor="white",edgecolor="black",lw=.85))
label(8.175,15.30,"Raw coefficients\n$C$",size=8.0)
for x,y,name in [(6.80,13.85,"LL"),(8.20,13.85,"LH"),(6.80,12.85,"HL"),(8.20,12.85,"HH")]:
    box(x,y,1.15,.73,name,size=8.0)
label(8.175,12.38,"Each $51\\times51$",size=7.8)
label(8.175,12.02,"$(c_A,c_V,c_H,c_D)$",size=7.8)
box(10.55,12.55,3.5,2.5,"Coefficient\nstandardization\n$Z:4\\times51\\times51$")
ax.add_patch(Circle((15.15,13.8),.43,facecolor="white",edgecolor="black",lw=.9))
label(15.15,13.8,r"$\times$",size=12)
label(15.25,15.65,"Band-wise scaling\n$\\widetilde Z_{bp}=g_b Z_{bp}$",size=8.0)
box(16.35,12.55,2.95,2.5,"ResNet18\n4-channel\n5-class head",trainable=True,size=8.0)
box(20.0,12.55,1.75,2.5,"5 logits\n$z\\in\\mathbb{R}^5$",size=8.0)
for start,end in [((2.65,13.8),(3.15,13.8)),((5.85,13.8),(6.45,13.8)),
                  ((9.9,13.8),(10.55,13.8)),((14.05,13.8),(14.72,13.8)),
                  ((15.58,13.8),(16.35,13.8)),((19.3,13.8),(20.0,13.8))]:
    arrow([start,end])
label(17.8,11.92,r"$\widetilde Z:4\times51\times51$",size=8.0)

# Descriptor path branches directly from raw C, before coefficient standardization.
box(.25,7.15,3.75,3.1,"Per-band statistics\nmean, mean-abs,\npopulation std,\nRMS; $d\\in\\mathbb{R}^{16}$",size=8.0)
box(4.65,7.35,3.7,2.7,"Descriptor\nstandardization\n$u\\in\\mathbb{R}^{16}$")
box(9.0,7.35,3.0,2.7,"Linear $16\\to16$\n+ ReLU\n$h\\in\\mathbb{R}^{16}$",trainable=True,size=8.0)
box(12.65,7.35,3.35,2.7,"Linear $16\\to4$\n+ $2\\times$Sigmoid\n4 outputs",trainable=True,size=8.0)
box(17.0,7.35,4.5,2.7,"Task-guided scales $g$\nLL / LH / HL / HH\n$g\\in(0,2)^4$\nNo Softmax",size=8.0)
arrow([(8.175,11.8),(8.175,11.0),(2.125,11.0),(2.125,10.25)])
label(4.5,11.35,"Raw $C$",size=8.0)
for start,end in [((4.0,8.7),(4.65,8.7)),((8.35,8.7),(9.0,8.7)),
                  ((12.0,8.7),(12.65,8.7)),((16.0,8.7),(17.0,8.7))]:
    arrow([start,end])
arrow([(19.25,10.05),(19.25,11.15),(15.15,11.15),(15.15,13.37)])
label(20.3,10.9,"4 scales",size=8.0)

# Local dashed feeds denote fixed constants, not batch/target adaptation.
box(10.55,16.15,3.5,1.0,r"Fixed $(m_b^C,s_b^C)$",size=8.0)
arrow([(12.3,16.15),(12.3,15.05)],dashed=True)
box(4.65,5.55,3.7,1.0,r"Fixed $(m_j^d,s_j^d)$",size=8.0)
arrow([(6.5,6.55),(6.5,7.35)],dashed=True)
label(14.8,6.0,"Initialization only: $W_2=0$, $b_2=0$\nInitial $g_b=1$ for every band",size=8.0)
label(.25,16.65,"Source train: augmentation before DWT.\nClean validation. Frozen source-test corruptions.",size=8.0,ha="left")

# Fitting protocol: no real images or invented coefficient maps are drawn.
ax.add_patch(Rectangle((.25,1.35),21.25,3.3,facecolor="0.97",edgecolor="black",lw=.75))
label(10.875,4.12,"Both moment sets: fitted once on unaugmented source training images",size=8.2,weight="bold")
label(.65,3.35,r"Coefficient moments: pool over images and spatial positions (4 means + 4 stds).",size=8.0,ha="left")
label(.65,2.62,r"Descriptor moments: pool over per-image descriptors (16 means + 16 stds).",size=8.0,ha="left")
label(.65,1.88,r"Fixed during validation/inference; two separately computed moment sets; denominator floor $\epsilon=10^{-6}$.",size=8.0,ha="left")
label(10.875,.60,"Single-sample shapes. White modules: fixed computations. Gray modules: learned parameters.\nDashed arrows: fixed moments. Solid arrows: sample-dependent tensors.",size=7.8)

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
bounds=fig.get_window_extent()
for t in texts:
    bb=t.get_window_extent(renderer)
    assert bb.x0>=bounds.x0 and bb.x1<=bounds.x1 and bb.y0>=bounds.y0 and bb.y1<=bounds.y1, t.get_text()
for t,x,y,w,h in boxed_texts:
    bb=t.get_window_extent(renderer)
    low=ax.transData.transform((x,y))
    high=ax.transData.transform((x+w,y+h))
    assert bb.x0>low[0]+1 and bb.x1<high[0]-1 and bb.y0>low[1]+1 and bb.y1<high[1]-1, t.get_text()
OUT.mkdir(parents=True, exist_ok=False)
metadata={"Title":"TGSG framework","Creator":"Matplotlib; plotting code assisted by Codex (OpenAI)",
          "CreationDate":None,"ModDate":None}
fig.savefig(OUT/"fig_framework.pdf",metadata=metadata)
fig.savefig(OUT/"fig_framework.png",dpi=300,facecolor="white")
plt.close(fig)
print(json.dumps({"pdf":str(OUT/"fig_framework.pdf"),"png":str(OUT/"fig_framework.png"),
                  "size_inches":[6.6,5.4],"minimum_font_pt":7.8,"matplotlib":matplotlib.__version__}))

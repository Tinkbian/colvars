"""Draw time and grid sensitivity from assess.py's JSON. Requires Matplotlib."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D


def render(assessment, out):
    data = json.loads(Path(assessment).read_text())
    runs = data["runs"]
    if len(runs) != 2:
        raise ValueError("Supply two matched repeats")
    to_ps = data["dt_fs"]/1000
    discard = data["discard_steps"]*to_ps
    end = runs[0]["full"]["end_inclusive"]*to_ps
    if data["retained"]["bind_kcal"] is None:
        raise ValueError("Incomplete coverage")
    # English fallback for servers without CJK fonts.
    faces = {f.name for f in font_manager.fontManager.ttflist}
    face = next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC")
                 if n in faces),None)
    def t(cn,en):
        return cn if face else en
    ink,muted,grid = "#102D43","#485F71","#dae5ec"
    colors = ("#006F78","#BD5327")
    plt.rcParams.update({"font.family":face or "DejaVu Sans","font.size":11,
                         "axes.unicode_minus":False, "text.color":ink,
                         "xtick.color":muted,"ytick.color":muted,"axes.edgecolor":"#b9c8d2",
                         "axes.spines.right":False,"axes.spines.top":False})
    fig=plt.figure(figsize=(12.2,7.6),facecolor="white")
    gs=fig.add_gridspec(1,2,left=.082,right=.963,bottom=.245,top=.685,wspace=.25)
    left,right=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
    fig.text(.058,.914,t("4hbv120 结合自由能初估","4hbv120 binding free energy estimate"),
             fontsize=21,weight="bold")
    fig.text(.058,.855,t(f"两组随机种子，每条路径 {end:.0f} ps，舍弃前 {discard:.0f} ps",
                         f"Two random seeds per leg, {end:.0f} ps each, first {discard:.0f} ps omitted")
             +"    ·    WTM-λABF    ·    300 K    ·    1 M",color=muted,fontsize=12)
    fig.text(.953,.910,f'{data["retained"]["bind_kcal"]:+.2f} kcal/mol',ha="right",
             weight="bold",fontsize=22)
    fig.text(.953,.855,t("适应期后两组的平均值","Mean after the initial interval"),
             ha="right",color=muted,fontsize=11)
    fig.add_artist(Line2D([.056,.963],[.802,.802],transform=fig.transFigure,color=grid))
    for i,r in enumerate(runs):
        label = t("组 ","Run ")+r["run"].removesuffix("L")
        rem = list(r["by_discard"].items())
        x = [int(c[0])*to_ps for c in rem]
        y = [c[1]["bind_kcal"] for c in rem]
        times = [c["end_inclusive"]*to_ps for c in r["cumulative"]]
        vals = [c["bind_kcal"] for c in r["cumulative"]]
        left.plot(times,vals,color=colors[i],lw=2.5,marker="o",ms=4,label=label)
        right.plot(x,y,marker="o",ms=6,color=colors[i],lw=2.4)
        right.scatter([discard],[r["retained"]["bind_kcal"]],s=130,linewidth=1.7,
                      ec="white",color=colors[i],zorder=6)
    left.set_title(t("从起点开始的累计积分","Cumulative integral from step zero"),
                   loc="left",fontsize=14,pad=14,color=ink)
    right.set_title(t("舍弃不同时长的早期数据后","Sensitivity to time discarded"),
                    loc="left",fontsize=14,pad=14,color=ink)
    left.set_xlabel(t("每条路径已模拟时间 (ps)","Elapsed time per leg (ps)"),labelpad=9)
    right.set_xlabel(t("舍弃时间 (ps)","Time discarded (ps)"),labelpad=9)
    left.set_xlim(0,end*1.03)
    left.xaxis.set_major_locator(MaxNLocator(nbins=7))
    right.set_xticks(x)
    right.axvline(discard,color="#596B77",lw=1.15,ls="--",zorder=1)
    for ax in [left,right]:
        ax.set_axisbelow(True)
        ax.set_ylabel("ΔG° (kcal/mol)",labelpad=9)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color=grid,lw=.9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    handles,labels=left.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower left",bbox_to_anchor=(.048,.09),frameon=False,
               ncol=2,fontsize=11)
    row = "      ".join(f'{r["run"].removesuffix("L")}   {r["retained"]["bind_kcal"]:+.2f}' for r in runs)
    fig.text(.963,.121,t("虚线所示的分析起点","At the indicated cutoff")+f"      {row}   kcal/mol",
             ha="right",color=ink,fontsize=11)
    fig.text(.058,.048,t("仅显示两条路径都覆盖全部 50 个分箱的积分。两组使用相同的 NPT 起始结构，仍需更长采样验证收敛。",
                         "Gaps indicate incomplete coverage. Both repeats share NPT starts. Longer sampling is needed to assess convergence."),
             color=muted,fontsize=10.5)
    fig.savefig(out,dpi=145)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assessment",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    render(args.assessment,args.out)

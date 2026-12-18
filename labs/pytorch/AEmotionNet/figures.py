"""Figures for the spectrogram regression experiment, from the saved clip and epoch data."""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from summarize import ROOT, NEW, SEEDS, predictions, read

FIG = ROOT.parents[1] / "reports/LaTeX/figures"
SUMMARY = ROOT.parent / "required/task6"
COLORS = ("#42708d", "#b75744", "#53825e")
DPI = 180


def axes_at(fig, region, left=0.0):
    x, y, w, h = region
    panels = []
    for i in range(2):
        ax = fig.add_axes([x+i*(w+left),y,w,h])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, alpha=.25)
        ax.tick_params(labelsize=10)
        panels.append(ax)
    return panels


def histories():
    series = []
    for seed in SEEDS:
        log = read(NEW / f"mean_var_{seed}" / "history.csv")
        fields = ("epoch", "train_mse", "val_mse", "val_ccc", "criterion")
        x = np.array([[float(row[key]) for row in log] for key in fields])
        selected = int(x[-1].argmin())
        if not np.array_equal(x[0],np.arange(1,len(log)+1)) or not np.isfinite(x).all():
            raise ValueError(f"Invalid epoch data for {seed}")
        series.append((seed, x, selected))
    return series


def learning_curves(fig, series, zh, region=(.093,.154,.392,.765), spacing=.097):
    loss, ccc = axes_at(fig,region,spacing)
    last = int(max(x[0,-1] for _,x,_ in series))
    for color,(seed,x,chosen) in zip(COLORS,series):
        epoch,train,val,score,_ = x
        loss.plot(epoch,train,"--",color=color,lw=1.5,alpha=.58)
        loss.plot(epoch,val,color=color,lw=1.5,label=str(seed))
        ccc.plot(epoch,score,color=color,lw=1.5,label=str(seed))
        ccc.plot(epoch[chosen],score[chosen],"o",color=color,ms=5,zorder=4)
    for ax in (loss,ccc):
        ax.set_xlabel("训练轮次" if zh else "Эпоха")
        ax.set_xlim(.5,last+.5)
        ax.set_xticks([1,*range(5,last+1,5)])
    loss.set_title("实线为验证集，虚线为训练集" if zh else
                   "Сплошная — валидация, штриховая — обучение",fontsize=9)
    ccc.set_title("圆点标记选中轮次" if zh else "Точки отмечают выбранные эпохи",fontsize=9)
    loss.set_ylabel("MSE")
    ccc.set_ylabel("平均 CCC" if zh else "Средний CCC")
    loss.legend(loc="upper right",ncol=3,fontsize=8,frameon=False,
                handlelength=1.55,handletextpad=.4,columnspacing=.85)
    # Leave a separate line for the legend above the observations.
    low,high=loss.get_ylim()
    loss.set_ylim(low,high+.12*(high-low))
    ccc.legend(loc="lower right",frameon=False,fontsize=8.5)


def comparison(fig, table, zh, region=(.093,.235,.392,.64), spacing=.097):
    errors, gap = axes_at(fig,region,spacing)
    models = ["STPNet","mean","mean_var"]
    labels = (["STPNet","仅均值","均值与方差"] if zh else
              ["STPNet","Среднее","Среднее\nи дисперсия"])
    pos = np.arange(len(labels))
    train,val = [np.array([float(table[part,m]["mse"]) for m in models])
                 for part in ("train","validation")]
    for ax in (errors,gap):
        ax.grid(False,axis="x")
        ax.set_xticks(pos,labels,fontsize=9)
        ax.set_xlim(-.58,2.58)
    errors.bar(pos-.175,train,.35,color=COLORS[0],label="训练集" if zh else "Обучение")
    errors.bar(pos+.175,val,.35,color=COLORS[1],label="验证集" if zh else "Валидация")
    errors.set_ylim(0,.107)
    errors.set_ylabel("MSE")
    errors.legend(frameon=False,loc="upper center",ncol=2,fontsize=8.5,
                  columnspacing=1.1,handlelength=1.5)
    gap.set_ylim(0,.028)
    gap.set_ylabel("MSE 差值" if zh else "Разность MSE")
    bars=gap.bar(pos,val-train,.53,color=COLORS[0])
    gap.bar_label(bars,fmt="%.5f",padding=3,fontsize=9)
    errors.set_title("训练集与验证集误差" if zh else "Ошибка на двух выборках",fontsize=10)
    gap.set_title("验证误差减去训练误差" if zh else "MSE на валидации минус MSE на обучении",fontsize=9)


def scatter(fig,zh):
    _,y,p = predictions(NEW/"mean_var_validation.csv")
    axes=axes_at(fig,(.083,.19,.401,.71),.095)
    for i,ax in enumerate(axes):
        lo,hi = (-1,1) if i==0 else (0,1)
        ax.scatter(y[:,i],p[:,i],s=15,alpha=.55,color=COLORS[i],edgecolors="none")
        ax.plot([lo,hi],[lo,hi],ls=":",lw=1,color=".3")
        ax.set_title((["效价","唤醒度"] if zh else ["Valence","Arousal"])[i],fontsize=12)
        ax.set_xlabel("标注值" if zh else "Разметка")
        ax.set_ylabel("预测值" if zh else "Прогноз")
        ax.set_xticks(np.linspace(lo,hi,5 if i==0 else 6))
        ax.set_yticks(ax.get_xticks())


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    SUMMARY.mkdir(parents=True,exist_ok=True)
    series = histories()
    table = {(r["split"],r["model"]):r for r in read(ROOT/"metrics.csv")}
    for seed,x,chosen in series:
        rec=table["validation",f"mean_var_{seed}"]
        if int(rec["selected"])!=x[0,chosen] or int(rec["last"])!=x[0,-1]:
            raise ValueError(f"Epoch mismatch for {seed}")
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for lang in ("ru","zh"):
        zh = lang=="zh"
        cn=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts),None)
        if zh and not cn:
            raise RuntimeError("Install a Chinese font to generate the translated figures.")
        with plt.rc_context({"font.family":cn if zh else "DejaVu Sans",
                             "axes.unicode_minus":not zh, "font.size":10}):
            for name,height,draw in [("curves",4.03,lambda fig:learning_curves(fig,series,zh)),
                                     ("gap",3.32,lambda fig:comparison(fig,table,zh)),
                                     ("scatter",3.94,lambda fig:scatter(fig,zh))]:
                fig=plt.figure(figsize=(9.9,height))
                draw(fig)
                fig.savefig(FIG/f"{name}-{lang}.png",dpi=DPI)
                plt.close(fig)
            fig=plt.figure(figsize=(9.9,7.45))
            learning_curves(fig,series,zh,(.093,.55,.392,.398))
            comparison(fig,table,zh,(.093,.09,.392,.308))
            fig.savefig(SUMMARY/f"overview-{lang}.png",dpi=DPI)
            plt.close(fig)
    shutil.copy2(FIG/"curves-ru.png",SUMMARY/"training_curves.png")


if __name__=="__main__":
    main()

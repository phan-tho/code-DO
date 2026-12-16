"""Render the static figures from saved MNIST pilot results."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "figures"


def read_rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=185, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")


def plot_pair_choices(plt):
    result_path = OUT / "label_pair_summary.json"
    if not result_path.exists():
        return
    results = json.loads(result_path.read_text())
    summary = results["settings_and_means"]
    contrasts = results["contrasts"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    sizes = (30, 100, 480)
    for i, n in enumerate(sizes):
        selected = next(r for r in summary if r["n"] == n and r["policy"] == "coactive_k15")
        delta = next(r for r in contrasts if r["n"] == n and r["policy"] == "coactive_k15"
                     and r["baseline"] == "iid" and r["metric"] == "test_loss")
        ax.scatter(i - .08, 1000 * selected["validation_gain_iid"], color="#aa5518",
                   marker="D", s=50, label="Validation gain used for selection" if i == 0 else None)
        gain = -delta["difference"]
        err = np.array([[gain + delta["high"]], [-delta["low"] - gain]]) * 1000
        ax.errorbar(i + .08, 1000 * gain, yerr=err, color="#007a76", fmt="o", capsize=5,
                    markersize=7, label="Test gain and paired 95% interval" if i == 0 else None)
    ax.axhline(0, color="#566474", linewidth=.8, linestyle="--")
    ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlim=(-.45, 2.48),
           xlabel="Labeled examples used to fit each classifier",
           ylabel="Reduction in squared loss vs. tuned iid dropout  (×10⁻³)",
           title="Choosing a separate mask for each correlated pair")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    finish(fig, "pair_validation_test")
    plt.close(fig)


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top":False,
                         "axes.spines.right": False, "font.size":10, "axes.titlelocation":"left",
                         "axes.titleweight":"bold", "axes.labelcolor":"#263241", "text.color":"#182533"})
    teal,orange,purple="#007a76","#bd641d","#6a5f97"
    rows=[r for r in read_rows("quartet_test.csv") if int(r["T"])==100]
    ctrl=json.loads((OUT/"quartet_controls_summary.json").read_text())
    cheap=json.loads((OUT/"cheap_selector_summary.json").read_text())["metrics"]
    fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
    colors={"high_coactivation":teal, "pair_matched":purple, "random":orange}
    for name,c in colors.items():
        g=[r for r in rows if r["group"]==name]
        ax[0].scatter([1e5*float(r["cal_even_minus_odd"]) for r in g],
                      [1e5*float(r["test_even_minus_odd"]) for r in g],s=12,alpha=.52,
                      c=c,label=name.replace("_"," "))
    v=ax[0].get_xlim();ax[0].plot(v,v,c="#425365",lw=.8,ls="--")
    ax[0].set(xlabel="Predicted loss difference  (×10⁻⁵)",ylabel="Test loss difference  (×10⁻⁵)",
              title="Predicting even minus odd")
    ax[0].legend(frameon=False,fontsize=8,loc="upper left")
    names=["Weights only","Always even","Mean path","Exact moments"]
    scores=[ctrl[1]["scores"]["pred_identity"]["raw_sign_accuracy"],ctrl[1]["even_wins"]/576,
            cheap["mean_path"]["sign_accuracy"],cheap["exact"]["sign_accuracy"]]
    ax[1].barh(names,np.array(scores)*100,color=["#a0abb3","#7c8690",orange,teal],height=.62)
    for i,s in enumerate(scores):ax[1].text(s*100 +1,i,f"{s*100:.1f}%",va="center",fontsize=9)
    ax[1].set_xlim(0,120);ax[1].set_xticks([0,25,50,75,100]);ax[1].set(xlabel="Correct signs across 576 fits (%)",title="Predictor at 100 steps")
    ax[1].spines["left"].set_visible(False);ax[1].tick_params(axis="y",length=0)
    proportions=np.array([r["even_wins"]/r["n"] for r in ctrl])*100
    ax[2].bar([0,1,2],proportions,color=[purple,teal,teal],width=.57)
    for j,(p,r) in enumerate(zip(proportions,ctrl)):ax[2].text(j,p+2.1,f'{r["even_wins"]}/576',ha="center",fontsize=10)
    ax[2].set(ylim=(0,111),xticks=[0,1,2],xticklabels=["20","100","300"],xlabel="SGD updates, fixed learning rate per quartet",
              ylabel="Fits where even masks win (%)",title="The winner changes with training")
    finish(fig,"quartet_predictions");plt.close(fig)

    if not (OUT/"full_head_summary.csv").exists():
        return
    rows=read_rows("full_head_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5),layout="constrained")
    methods=[("iid50","Independent, keep 50%"),("rollout","Selected parity, keep 50%"),
             ("mask_mean","Mask-averaged gradient"),("iid75","Independent, keep 75%"),
             ("iid90","Independent, keep 90%"),("no_dropout","No dropout")]
    for j,(ax,n) in enumerate(zip(axes,("256","1024"))):
        data={r["method"]:float(r["test_mse"]) for r in rows if r["n"]==n}
        labels=[b for a,b in methods];ys=np.arange(len(labels))
        ax.barh(ys,[data[a] for a,b in methods],height=.55,color=["#6d7a88",teal,purple,"#89939f","#89939f",orange])
        for i,(a,b) in enumerate(methods):
            ax.text(data[a]+.006,i,f"{data[a]:.4f}",va="center",fontsize=9)
        ax.set(xlim=(0,max(data.values())*1.2),yticks=ys,yticklabels=labels if not j else [],
               xlabel="Test squared error per image (sum over 10 digits)",title=f"{int(n):,} labeled head examples")
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    finish(fig,"full_head_baselines");plt.close(fig)
    plot_pair_choices(plt)


if __name__=="__main__":
    with TemporaryDirectory() as fontcache:
        os.environ.setdefault("MPLCONFIGDIR",fontcache)
        run()

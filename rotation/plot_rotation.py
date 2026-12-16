"""Render the four-panel signal-rotation figure from the saved experiments."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
BLUE = "#32689a"
ORANGE = "#ae501a"
GREEN = "#00776b"
GRAY = "#525e6b"
PURPLE = "#795389"


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 10,
        "axes.labelcolor": "#303b45", "text.color": "#192c3c",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    fig.get_layout_engine().set(wspace=.10, hspace=.13)
    labels = json.loads((HERE / "sign_rule_summary.json").read_text())
    mnist = json.loads((HERE / "mnist_summary.json").read_text())["experiments"]

    slot = axes[0, 0].get_subplotspec().subgridspec(2, 1, height_ratios=(3.2, 1), hspace=.04)
    axes[0, 0].remove()
    ax = axes[0, 0] = fig.add_subplot(slot[0])
    strip = fig.add_subplot(slot[1], sharex=ax)
    u = np.linspace(0, 1, 401)
    g = np.array([1.8, .2])[:, None]
    for h, name, color, style in [(-1, "Opposed", ORANGE, "-"), (0, "Independent", GRAY, "--"),
                                  (1, "Shared", GREEN, "-")]:
        lam = np.array([1 + .8*h, 1 - .8*h])[:, None]
        shrink = g / (g + lam)
        risk = (np.vstack((1-u, u))*(1-shrink)**2 + .2*shrink**2).sum(axis=0)
        ax.plot(u, risk, style, color=color, label=name, lw=2.25)
    ax.plot(.22, .35, marker="o", color="white", markeredgecolor="#162a38", zorder=4)
    ax.annotate("Endpoint tie at 0.22", (.22, .35), (.035, .61),
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": .8}, fontsize=9)
    ax.set(xlim=(0, 1), ylim=(.13, 1.01), yticks=(.2,.4,.6,.8,1.),
           ylabel="Expected excess squared risk", title="A   Fixed design and 50% keep probability")
    ax.legend(loc="upper left", frameon=False, fontsize=8.6, ncol=3)
    ax.tick_params(labelbottom=False)
    with (HERE / "exact_curve.csv").open() as file:
        curve = list(csv.DictReader(file))
    u_opt = np.array([float(r["u"]) for r in curve])
    h_opt = np.array([float(r["h_fixed_opt"]) for r in curve])
    check = json.loads((HERE / "exact_checks.json").read_text())
    jump = check["unrestricted_fixed_q_sign_switch"]
    left, right = check["switch_optimal_h"]
    for x, y in [(np.r_[u_opt[u_opt < jump], jump], np.r_[h_opt[u_opt < jump], left]),
                 (np.r_[jump, u_opt[u_opt > jump]], np.r_[right, h_opt[u_opt > jump]])]:
        strip.plot(x, y, color=PURPLE, lw=2)
    strip.plot([jump, jump], [left, right], '.', color=PURPLE, ms=7)
    strip.axhline(0, color=GRAY, lw=.6, ls="--")
    strip.set(ylim=(-1.3, 1.4), yticks=(-1,0,1), ylabel="Best mask\ncorrelation",
              xlabel="Fraction of signal variance in the difference")

    ax = axes[0, 1]
    modes = {"centered": "centered", "centered_bias": "centered + bias", "raw_bias": "raw + bias"}
    trials = [r for r in mnist if r["n"] == 40 or (r["pair_id"] == 0 and r["feature_mode"] == "centered")]
    trials.sort(key=lambda r: (r["n"], list(modes).index(r["feature_mode"]), r["pair_id"]))
    for j, trial in enumerate(trials):
        y = len(trials)-j-1
        obs, = trial["roots_empirical"]
        lo, hi = trial["bootstrap_root_ci"]
        ax.errorbar(obs, y-.09, xerr=[[obs-lo], [hi-obs]], fmt="o", color=BLUE, capsize=3,
                    label="Official test" if j == 0 else None)
        ax.scatter(trial["roots_predicted"], y+.10, marker="D", color=ORANGE, s=28,
                   label="Predicted" if j == 0 else None, zorder=3)
    rowlabels = [f'{r["neuron_1"]}, {r["neuron_2"]}   ·   '
                 f'{modes[r["feature_mode"]]}   ·   n={r["n"]}'
                 for r in trials]
    ax.set(yticks=np.arange(len(trials))[::-1], yticklabels=rowlabels, ylim=(-.55, len(trials)+.45),
           xlim=(.15, .42), xlabel="Signal fraction at the shared–opposed crossover",
           title="B   Crossover on frozen MNIST neuron pairs")
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9, borderaxespad=.15)

    ax = axes[1, 0]
    ds = np.linspace(0, 20, 151)
    for n, color in [(20, GRAY), (40, BLUE), (160, GREEN)]:
        points = [r for r in labels["near_switch"] if r["n"] == n]
        accuracy = ndtr(np.sqrt(n / labels["noise_variance"])*np.sin(np.deg2rad(ds)))
        ax.plot(ds, 100*accuracy, lw=2, color=color, label=f"{n} labels")
        ax.scatter([r["half_separation_degrees"] for r in points],
                   [100*r["empirical_accuracy"] for r in points], s=30, color=color, zorder=3)
    ax.set(xlim=(-.4, 20.5), ylim=(47, 100), xticks=(0, 5, 10, 15, 20),
           xlabel="Angular distance of each target from the crossover (degrees)",
           ylabel="Correct endpoint choices (%)", title="C   How well can labels identify the winner?")
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    ax = axes[1, 1]
    with (HERE / "mnist_evaluation.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["n"] == "40" and r["pair_id"] == "0"
                and r["feature_mode"] == "centered"]
    for policy, name, color, style in [
        ("common_iid", "Independent, one rate", GRAY, "--"),
        ("ind_rates", "Independent, two rates", BLUE, "-."),
        ("joint", "Coupled, one rate", ORANGE, "-"),
        ("directional", "Sum/difference ridge", PURPLE, ":"),
    ]:
        vals = sorted((float(r["u"]), float(r["empirical_test"])) for r in rows if r["policy"] == policy)
        ax.plot(*zip(*vals), ls=style, lw=2.15, color=color, label=name)
    ax.set(xlim=(0, 1), ylim=(.14, .475), xlabel="Fraction of signal variance in the difference",
           ylabel="Test excess squared risk", title="D   Risk after target-informed tuning on pair 7, 9")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=2)

    for ax in axes.flat:
        ax.grid(axis="y", linewidth=.5, alpha=.19)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "signal_rotation.png", dpi=175, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "signal_rotation.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        draw()

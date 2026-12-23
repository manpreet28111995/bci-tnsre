import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OS_EPS_GRID
from style import BLUE, COL, GREY, INK, ORANGE, save, setup

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "..", "..", "results", "summary_os.json")))["a"]["mia"]
S0 = json.load(open(os.path.join(HERE, "..", "..", "results", "summary.json")))


def main():
    setup()
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    e = OS_EPS_GRID
    for prefix, label, mk, ls, col in (("dp", "One-shot", "o", "-", INK), ("it", "Iterative logistic", "s", "--", BLUE)):
        m = [S["%s_%g" % (prefix, x)]["patient_auc"]["mean"] for x in e]
        sd = [S["%s_%g" % (prefix, x)]["patient_auc"]["sd"] for x in e]
        ax.errorbar(e, m, yerr=sd, color=col, marker=mk, ls=ls, ms=4, capsize=2, elinewidth=0.6, label=label)
    ax.axhline(S["clip_only"]["patient_auc"]["mean"], color=GREY, lw=0.8, ls="-.", label="Non-private one-shot")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":", label="Chance")
    ax.set_xscale("log")
    ax.set_xticks(e)
    ax.set_xticklabels([str(x) for x in e])
    ax.minorticks_off()
    ax.set_xlim(0.42, 10.5)
    ax.set_xlabel(r"Client-level privacy budget $\varepsilon$ ($\delta=10^{-3}$)")
    ax.set_ylabel("Patient-level membership AUC")
    ax.set_ylim(0.44, 0.72)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, fontsize=7)
    save(fig, "fig_mia")


if __name__ == "__main__":
    main()

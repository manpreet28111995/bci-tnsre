import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import RHO_GRID
from style import BLUE, COL, GREY, INK, save, setup

S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summary.json")))


def main():
    setup()
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    d = S["detector"]
    for key, label, mk, ls, col in (("cov", "Covariance consistency", "o", "-", INK), ("lr", "Learned spectral", "s", "--", BLUE)):
        m = [d["rho%g_%s_auc" % (r, key)]["mean"] for r in RHO_GRID]
        sd = [d["rho%g_%s_auc" % (r, key)]["sd"] for r in RHO_GRID]
        ax.errorbar(RHO_GRID, m, yerr=sd, color=col, marker=mk, ls=ls, ms=4, capsize=2, elinewidth=0.6, label=label)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(RHO_GRID)
    ax.set_xticklabels([str(r) for r in RHO_GRID])
    ax.minorticks_off()
    ax.set_xlim(min(RHO_GRID) * 0.8, max(RHO_GRID) * 1.25)
    ax.set_ylim(0.3, 1.04)
    ax.set_xlabel("Injection amplitude (multiples of channel SD)")
    ax.set_ylabel("Detection AUC")
    ax.legend(loc="lower right")
    save(fig, "fig_detector")


if __name__ == "__main__":
    main()

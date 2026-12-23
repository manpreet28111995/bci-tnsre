import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OS_SCALE_N
from style import BLUE, COL, GREY, INK, save, setup

S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summary_os.json")))["a"]["scaling"]


def main():
    setup()
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    n = OS_SCALE_N
    for kind, label, mk, ls, col in (("nonprivate", "Non-private", "s", "--", GREY), ("dp", r"Private, $\varepsilon=1$", "o", "-", INK)):
        m = [S[str(k)][kind]["mean"] * 100 for k in n]
        sd = [S[str(k)][kind]["sd"] * 100 for k in n]
        ax.errorbar(n, m, yerr=sd, color=col, marker=mk, ls=ls, ms=4, capsize=2, elinewidth=0.6, label=label)
    ax.axhline(50, color=GREY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(x) for x in n])
    ax.minorticks_off()
    ax.set_xlim(8, 105)
    ax.set_ylim(43, 75)
    ax.set_xlabel("Number of training clients $N$")
    ax.set_ylabel("Unseen-subject accuracy (%)")
    ax.legend(loc="lower right")
    save(fig, "fig_scaling")


if __name__ == "__main__":
    main()

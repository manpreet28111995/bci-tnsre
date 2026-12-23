import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import BLUE, COL, GREY, INK, ORANGE, save, setup

S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summary_os.json")))["b"]["pooled"]


def main():
    setup()
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    spec = (("pn_only", "PhysioNet only", "s", GREY, -0.2), ("dr_only", "Dreyer only", "^", BLUE, 0.0), ("pooled", "Both datasets", "o", INK, 0.2))
    for key, label, mk, col, off in spec:
        xs, ys, lo, hi = [], [], [], []
        for i, ds in enumerate(("pn", "dr")):
            ci = S["%s_%s" % (key, ds)]["dp"]["1"]
            xs.append(i + off)
            ys.append(ci[0] * 100)
            lo.append((ci[0] - ci[1]) * 100)
            hi.append((ci[2] - ci[0]) * 100)
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ls="none", ms=5, capsize=2, elinewidth=0.7, label=label)
    ax.axhline(50, color=GREY, lw=0.8, ls=":")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PhysioNet", "Dreyer"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(48, 77)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Test dataset")
    ax.set_ylabel(r"Accuracy at $\varepsilon=1$ (%)")
    ax.legend(loc="upper left", title="Training data", title_fontsize=7.5, ncol=3, columnspacing=0.8, handlelength=1.0, fontsize=7)
    save(fig, "fig_cross")


if __name__ == "__main__":
    main()

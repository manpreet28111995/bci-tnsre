import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import OS_EPS_GRID
from style import BLUE, COL, GREY, INK, ORANGE, save, setup

S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summary_os.json")))["a"]["accuracy"]


def series(prefix):
    keys = ["%s_%g" % (prefix, e) for e in OS_EPS_GRID]
    m = [S[k]["mean_ci"][0] * 100 for k in keys]
    lo = [S[k]["mean_ci"][1] * 100 for k in keys]
    hi = [S[k]["mean_ci"][2] * 100 for k in keys]
    return m, lo, hi


def main():
    setup()
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    e = OS_EPS_GRID
    m, lo, hi = series("dp")
    ax.errorbar(e, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]], color=INK, marker="o", ms=4, lw=1.1, capsize=2, elinewidth=0.6, label="One-shot tangent-space (proposed)")
    m2, lo2, hi2 = series("it")
    ax.errorbar([x * 1.04 for x in e], m2, yerr=[[a - b for a, b in zip(m2, lo2)], [b - a for a, b in zip(m2, hi2)]], color=BLUE, marker="s", ms=3.6, lw=1.0, ls="--", capsize=2, elinewidth=0.6, label="Iterative DP-FedAvg logistic")
    eg = S["eegnet_dpfedavg"]["mean_ci"]
    ax.errorbar([8.8 * 1.0], [eg[0] * 100], yerr=[[(eg[0] - eg[1]) * 100], [(eg[2] - eg[0]) * 100]], color=ORANGE, marker="^", ms=5, ls="none", capsize=2, elinewidth=0.6, label="DP-FedAvg EEGNet")
    fb = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summary_bench.json")))["physionet"]["dpfedbs"]["mean_ci"]
    ax.errorbar([8.8 * 1.07], [fb[0] * 100], yerr=[[(fb[0] - fb[1]) * 100], [(fb[2] - fb[0]) * 100]], color=ORANGE, marker="v", ms=5, mfc="white", ls="none", capsize=2, elinewidth=0.6, label="DP-FedBS EEGNet")
    ax.axhline(S["clip_only"]["mean_ci"][0] * 100, color=GREY, lw=0.8, ls="-.")
    ax.text(0.47, S["clip_only"]["mean_ci"][0] * 100 + 0.5, "Non-private one-shot", fontsize=7.5, color=GREY, va="bottom")
    ax.axhline(50, color=GREY, lw=0.8, ls=":")
    ax.text(0.47, 50.4, "Chance", fontsize=7.5, color=GREY, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(e)
    ax.set_xticklabels([str(x) for x in e])
    ax.minorticks_off()
    ax.set_xlim(0.42, 11.2)
    ax.set_ylim(32, 76)
    ax.set_xlabel(r"Client-level privacy budget $\varepsilon$ ($\delta=10^{-3}$)")
    ax.set_ylabel("Unseen-subject accuracy (%)")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "fig_privacy_utility")


if __name__ == "__main__":
    main()

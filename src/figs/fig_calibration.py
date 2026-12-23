import json
import os

import matplotlib.pyplot as plt
import numpy as np

from style import BLUE, COL, GREY, INK, ORANGE, save, setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
D = json.load(open(os.path.join(RES, "online_os.json")))
STYLES = (("nonprivate", "Non-private", INK, "o", "-", -0.45), ("8.8", r"$\varepsilon=8.8$", BLUE, "s", "--", 0.0),
          ("1.0", r"$\varepsilon=1$", ORANGE, "^", "-.", 0.45))


def mean_ci(v, rng):
    v = np.asarray(v) * 100
    boot = v[rng.randint(0, v.size, (10000, v.size))].mean(axis=1)
    return v.mean(), v.mean() - np.percentile(boot, 2.5), np.percentile(boot, 97.5) - v.mean()


def main():
    setup()
    rng = np.random.RandomState(0)
    ks = D["k_grid"]
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    for key, label, color, marker, ls, off in STYLES:
        for i, (xs, modes) in enumerate(((ks, ["first%d" % k for k in ks]), ([38], ["causal"]), ([45], ["all"]))):
            s = [mean_ci(D["accuracy"][key][m], rng) for m in modes]
            ax.errorbar([x + off for x in xs], [a for a, _, _ in s], yerr=[[b for _, b, _ in s], [c for _, _, c in s]],
                        color=color, marker=marker, ls=ls if i == 0 else "none", capsize=2, elinewidth=0.6,
                        label=label if i == 0 else None)
    ax.axvline(34, color=GREY, lw=0.6)
    ax.axhline(50, color=GREY, lw=0.8, ls=":")
    ax.text(1.5, 50.5, "Chance", fontsize=7.5, color=GREY, va="bottom")
    ax.set_xticks(ks + [38, 45])
    ax.set_xticklabels([str(k) for k in ks] + ["Past\nonly", "All"])
    ax.set_xlim(-2.5, 48.5)
    ax.set_ylim(48, 78)
    ax.set_xlabel("Trials of the new user available for normalisation")
    ax.set_ylabel("Accuracy on trials 31 to 45 (%)")
    ax.legend(loc="upper left", ncol=3, fontsize=7)
    save(fig, "fig_calibration")


if __name__ == "__main__":
    main()

import json
import os
import sys

import matplotlib.pyplot as plt
import mne
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import COMMON_CHANNELS
from oneshot import vec_to_matrix
from style import COL, save, setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
W = json.load(open(os.path.join(RES, "online_weights.json")))
PANELS = (("nonprivate", "Non-private"), ("8.8", r"$\varepsilon=8.8$"), ("1.0", r"$\varepsilon=1$"))
MARK = ["C3", "C4"]


def main():
    setup()
    info = mne.create_info(COMMON_CHANNELS, 80.0, "eeg")
    info.set_montage("colin27_1005")
    maps = [np.diag(vec_to_matrix(np.asarray(W[k][0][0]), len(COMMON_CHANNELS))) for k, _ in PANELS]
    lim = max(np.abs(m).max() for m in maps)
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.55))
    for ax, m, (_, title) in zip(axes, maps, PANELS):
        mask = np.array([c in MARK for c in COMMON_CHANNELS])
        im, _ = mne.viz.plot_topomap(m, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-lim, lim), contours=4, sensors=True,
                                     mask=mask, mask_params={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4.5, "markeredgewidth": 0.8})
        ax.set_title(title, fontsize=8)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.09, pad=0.06, aspect=30)
    cb.set_label("Released weight (right minus left)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    save(fig, "fig_topography")


if __name__ == "__main__":
    main()

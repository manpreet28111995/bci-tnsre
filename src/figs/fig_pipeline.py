import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from style import FULL, GREY, INK, LIGHT, save, setup

FS = 7.5


def box(ax, x, y, w, h, text, fill=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill or "white", ec=INK, lw=0.7, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.25, zorder=3)


def region(ax, x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1))
    ax.text(x + 0.08, y + h - 0.06, title, ha="left", va="top", fontsize=FS, style="italic", color=INK)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=4)


def main():
    setup()
    fig, ax = plt.subplots(figsize=(FULL, 2.55))
    ax.set_xlim(0, FULL)
    ax.set_ylim(0, 2.55)
    ax.axis("off")
    ax.grid(False)
    region(ax, 0.03, 1.38, FULL - 0.06, 1.14, r"Client $k$ (raw signals remain on site)")
    bw, bh, gap, y1 = 1.2, 0.68, 0.22, 1.47
    x0 = 0.2
    texts = ["Euclidean-aligned\nwindows", r"Log-covariance" "\n" r"features $\mathbf{f}\in\mathbb{R}^{435}$", "Local z-scoring\nof each feature", r"Class-mean" "\n" r"difference $\mathbf{d}_k$", r"Clip to" "\n" r"$\|\mathbf{d}_k\|_2\leq C$"]
    xs = [x0 + i * (bw + gap) for i in range(5)]
    for x, t in zip(xs, texts):
        box(ax, x, y1, bw, bh, t)
    for i in range(4):
        arrow(ax, (xs[i] + bw, y1 + bh / 2), (xs[i + 1], y1 + bh / 2))
    region(ax, 3.55, 0.03, FULL - 3.58, 1.22, "Server (single release)")
    y2 = 0.12
    bx1 = xs[4] - 0.0
    box(ax, 5.8, y2, 1.2, 0.68, "Sum of clipped\n" r"$\mathbf{d}_k$ and noise" "\n" r"$\mathcal{N}(0,(zC)^2\mathbf{I})$")
    box(ax, 4.2, y2, 1.2, 0.68, r"Divide by $N$," "\n" r"release $\mathbf{w}$", fill=LIGHT)
    arrow(ax, (xs[4] + bw / 2, y1), (xs[4] + bw / 2, y2 + 0.68))
    arrow(ax, (5.8, y2 + 0.34), (5.4, y2 + 0.34))
    region(ax, 0.03, 0.03, 3.42, 1.22, "Unseen subject (no labels needed)")
    box(ax, 0.2, y2, 1.4, 0.68, "Unlabelled windows,\nown z-scoring" "\n" r"$\mathbf{f}$")
    box(ax, 1.95, y2, 1.3, 0.68, "Predicted class" "\n" r"$\mathrm{sign}(\mathbf{w}^{\top}\mathbf{f})$")
    arrow(ax, (1.6, y2 + 0.34), (1.95, y2 + 0.34))
    arrow(ax, (4.2, y2 + 0.34), (3.25, y2 + 0.34))
    save(fig, "fig_pipeline")


if __name__ == "__main__":
    main()

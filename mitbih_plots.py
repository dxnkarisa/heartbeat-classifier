import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

CLASSES = ["Normal", "S beat", "V beat", "F beat"]
COLORS = ["#2E75B6", "#ED7D31", "#C00000", "#7030A0"]
TRAIN, TEST = "#256D9C", "#D87838"
BG, INK, GRID = "#F5F7FA", "#193247", "#DCE4EB"

def style(ax):
    ax.set_facecolor(BG)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)

def canvas(n=2, size=(12, 4.8)):
    fig, axs = plt.subplots(1, n, figsize=size, layout="constrained")
    fig.patch.set_facecolor(BG)
    for ax in np.atleast_1d(axs):
        style(ax)
    return fig, axs

def heading(ax, title, subtitle):
    ax.set_title(title + "\n" + subtitle, loc="left", color=INK,
                 fontsize=12, fontweight="bold", pad=14)

def save(fig, filename):
    fig.savefig(filename, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")

def plot_imbalance(counts, w):
    counts, w = np.asarray(counts), np.asarray(w)
    fig, axs = canvas()
    ax = axs[0]
    bars = ax.bar(CLASSES, counts, color=COLORS, width=.62)
    ax.set_yscale("log")
    ax.set_ylim(.7, max(counts.max(), 1) * 5)
    heading(ax, "01  Class distribution", "Observed beats · logarithmic scale")
    ax.set_ylabel("Beats")
    for bar, c in zip(bars, counts):
        if c > 0:
            ax.annotate(f"{int(c):,}\n{c / counts.sum():.1%}",
                        (bar.get_x() + bar.get_width()/2, c),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax = axs[1]
    raw = counts / counts.sum() * 100
    weighted = counts * w
    weighted = weighted / weighted.sum() * 100
    x = np.arange(4)
    ax.bar(x-.19, raw, .36, color="#68788A", label="Plain loss")
    ax.bar(x+.19, weighted, .36, color="#218F80", label="Weighted loss")
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Share of total weight (%)")
    heading(ax, "02  Training influence", "Relative contribution by class")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "imbalance.png")
    return fig

def plot_labels(M, used):
    M = np.asarray(M)
    fig, ax = canvas(1, (7.5, max(5, len(used)*.24 + 1.8)))
    ax.grid(False)
    image = ax.imshow(M + 1, cmap="Blues", aspect="auto",
                      norm=LogNorm(vmin=1, vmax=max(2, int(M.max())+1)))
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(len(used)), used, fontsize=8)
    ax.set_ylabel("Record")
    heading(ax, "Beat counts by record", "Cell values are counts · colour uses log(count + 1)")
    for i in range(M.shape[0]):
        for j in range(4):
            value = int(M[i, j])
            shade = image.norm(value + 1)
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    fontsize=8, color="white" if shade > .55 else INK)
    fig.colorbar(image, ax=ax, shrink=.65, pad=.03, label="Count + 1 (log scale)")
    save(fig, "label_map.png")
    return fig

def plot_split(y, rec, b_train, b_test, p_train, p_test):
    y, rec = np.asarray(y), np.asarray(rec)
    fig, axs = canvas(size=(12, 5.2))
    for ax, title, tr, te in [(axs[0], "A  Random by beat", b_train, b_test),
                               (axs[1], "B  By record (DS1 / DS2)", p_train, p_test)]:
        x = np.arange(4)
        train = np.bincount(y[tr], minlength=4)
        test = np.bincount(y[te], minlength=4)
        ax.bar(x-.19, train, .36, color=TRAIN, label="Train")
        ax.bar(x+.19, test, .36, color=TEST, label="Test")
        ax.set_yscale("log")
        ax.set_ylim(.7, max(train.max(), test.max(), 1)*5)
        ax.set_xticks(x, CLASSES)
        ax.set_ylabel("Beats (log scale)")
        overlap = len(set(rec[tr]) & set(rec[te]))
        heading(ax, title, f"{overlap} records shared between sets")
        ax.legend(frameon=False, loc="upper right")
    save(fig, "split.png")
    return fig


def plot_results(loss_plain, loss_weighted, res_plain, res_weighted, classes, split):
    bg, ink, grid = "#F5F7FA", "#193247", "#DCE4EB"
    plain, weighted = "#68788A", "#218F80"
    fig = plt.figure(figsize=(15, 5), layout="constrained", facecolor=bg)
    axs = fig.subplots(1, 3)
    for ax in axs:
        ax.set_facecolor(bg)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid)
    ax = axs[0]
    for values, color, name in [(loss_plain, plain, "Plain"),
                                 (loss_weighted, weighted, "Weighted")]:
        ax.plot(range(1, len(values)+1), values, color=color,
                marker="o", markersize=3, linewidth=2, label=name)
    ax.set_title("01  Training loss\nLoss scales can differ", loc="left", color=ink, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False)
    ax = axs[1]
    x = np.arange(len(classes))
    ax.bar(x-.19, [100*res_plain["recall"][c] for c in classes], .36,
           color=plain, label="Plain")
    ax.bar(x+.19, [100*res_weighted["recall"][c] for c in classes], .36,
           color=weighted, label="Weighted")
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Recall (%)")
    ax.set_title("02  Test recall\nBy beat class", loc="left", color=ink, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax = axs[2]
    cm = np.asarray(res_weighted["confusion"])
    denom = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, denom, out=np.zeros_like(cm, dtype=float), where=denom != 0)
    ax.grid(False)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(x, classes, rotation=30, ha="right")
    ax.set_yticks(x, classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("03  Weighted confusion\nRow-normalized recall", loc="left", color=ink, fontweight="bold")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i,j]:.0%}", ha="center", va="center",
                    color="white" if norm[i,j] > .55 else ink, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.75, label="Fraction of true class")
    fig.suptitle(f"Model results  ·  {split} split", color=ink, fontsize=16, fontweight="bold")
    fig.savefig(f"results_{split}.png", dpi=180, facecolor=bg, bbox_inches="tight")
    return fig
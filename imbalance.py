import numpy as np
import matplotlib.pyplot as plt

CLASSES = ["Normal", "S beat", "V beat", "F beat"]
COLORS = ["#2E75B6", "#ED7D31", "#C00000", "#7030A0"]
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

data = np.load("beats.npz")
X, y, rec = data["X"], data["y"], data["rec"]
n = len(y)


def weights_from(labels):
    counts = np.bincount(labels, minlength=4).astype(float)
    return counts, len(labels) / (4 * np.maximum(counts, 1))     # total / (4 x count)


# ---- 1. the whole dataset
counts, w = weights_from(y)
print(f"total beats: {n}")
print(f"\n{'class':8s}{'count':>8s}{'share':>8s}{'weight':>9s}{'count x weight':>16s}")
for k, name in enumerate(CLASSES):
    print(f"{name:8s}{int(counts[k]):8d}{counts[k] / n:8.1%}{w[k]:9.2f}{counts[k] * w[k]:16.0f}")
print(f"\n'always say normal' accuracy : {counts[0] / n:.1%}")
print(f"'always say normal' recall on the {int(counts[1:].sum())} abnormal beats: 0%")
print(f"a fusion beat counts {w[3] / w[0]:.0f}x more than a normal beat in the weighted loss")
print("note: count x weight is the same for every class, so each class gets an equal vote")

# ---- 2. preview of the patient split (DS1 trains, DS2 tests)
tr = np.isin(rec, DS1)
te = np.isin(rec, DS2)
ctr, wtr = weights_from(y[tr])
cte = np.bincount(y[te], minlength=4)
print(f"\npatient split preview: train (DS1) = {tr.sum()} beats, test (DS2) = {te.sum()} beats")
print(f"{'class':8s}{'train':>8s}{'test':>8s}{'train weight':>14s}")
for k, name in enumerate(CLASSES):
    print(f"{name:8s}{int(ctr[k]):8d}{int(cte[k]):8d}{wtr[k]:14.2f}")
print(f"always-normal accuracy on the DS2 test set: {cte[0] / max(cte.sum(), 1):.1%}")
print("these train weights (not the full-data ones) are what the weighted model will use")

# ---- 3. chart
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
bars = axs[0].bar(CLASSES, counts, color=COLORS)
axs[0].set_yscale("log")
axs[0].set_ylabel("beats (log scale)")
axs[0].set_title("What the data contains", fontsize=10, fontweight="bold")
for b, c in zip(bars, counts):
    axs[0].text(b.get_x() + b.get_width() / 2, c * 1.2, f"{c / n:.1%}", ha="center", fontsize=9)
axs[0].set_ylim(top=counts.max() * 8)

x = np.arange(4)
raw_share = counts / n * 100
wt_share = counts * w / (counts * w).sum() * 100
axs[1].bar(x - 0.2, raw_share, 0.4, color="#5A6275", label="plain loss")
axs[1].bar(x + 0.2, wt_share, 0.4, color="#2CB5A0", label="class-weighted loss")
axs[1].set_xticks(x); axs[1].set_xticklabels(CLASSES)
axs[1].set_ylabel("share of the training signal (%)")
axs[1].set_title("How much each class influences training", fontsize=10, fontweight="bold")
axs[1].legend(frameon=False)
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("imbalance.png", dpi=150)
print("\nsaved imbalance.png")
plt.show()
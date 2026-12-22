import os
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import wfdb

warnings.filterwarnings("ignore", category=DeprecationWarning)   # hide the rdrecord/rdann notices

DB_DIR = "mitdb"
FS = 360                      # samples per second
HALF = 90                     # samples each side of the R peak -> 180-sample window
PACED = {"102", "104", "107", "217"}
CLASSES = ["Normal", "S beat", "V beat", "F beat"]
SYMBOL_TO_CLASS = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
                   "A": 1, "a": 1, "J": 1, "S": 1,
                   "V": 2, "E": 2,
                   "F": 3}

records = sorted(f[:-4] for f in os.listdir(DB_DIR) if f.endswith(".dat"))
used = [r for r in records if r not in PACED]
print(f"records on disk: {len(records)} | paced records dropped: {len(records) - len(used)} | used: {len(used)}")

X, y, rec_ids = [], [], []
stats = Counter()

for r in used:
    signal = wfdb.rdrecord(f"{DB_DIR}/{r}").p_signal[:, 0]       # first channel
    ann = wfdb.rdann(f"{DB_DIR}/{r}", "atr")
    for pos, sym in zip(ann.sample, ann.symbol):
        stats["annotations seen"] += 1
        if sym not in SYMBOL_TO_CLASS:                            # rule 2: not a classifiable beat
            stats["dropped: unused symbol"] += 1
            continue
        if pos - HALF < 0 or pos + HALF > len(signal):            # rule 3: window would run off the end
            stats["dropped: too near an edge"] += 1
            continue
        w = signal[pos - HALF: pos + HALF]
        if np.isnan(w).any():
            stats["dropped: missing values"] += 1
            continue
        w = (w - w.mean()) / (w.std() + 1e-8)                     # normalise this window
        X.append(w)
        y.append(SYMBOL_TO_CLASS[sym])
        rec_ids.append(r)
        stats["kept"] += 1

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
rec_ids = np.array(rec_ids)

print("\n--- cleaning summary ---")
for k, v in stats.items():
    print(f"{k:28s} {v:7d}")

print("\n--- result ---")
print("X shape (beats, samples):", X.shape)
print("y shape                 :", y.shape)
print("window length           :", X.shape[1], "samples =", X.shape[1] / FS, "seconds")
print("first window mean / std :", round(float(X[0].mean()), 4), "/", round(float(X[0].std()), 4))
for k, name in enumerate(CLASSES):
    print(f"  {name:7s} {int((y == k).sum()):6d}  ({(y == k).mean():.1%})")

np.savez_compressed("beats.npz", X=X, y=y, rec=rec_ids)
print("\nsaved beats.npz")

# real version of the 'four classes' figure: 40 random beats per class plus the average
rng = np.random.default_rng(0)
t = np.arange(-HALF, HALF) / FS * 1000
colors = ["#2E75B6", "#ED7D31", "#C00000", "#7030A0"]
fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
for k, ax in enumerate(axs.ravel()):
    idx = np.where(y == k)[0]
    for i in rng.choice(idx, size=min(40, len(idx)), replace=False):
        ax.plot(t, X[i], color=colors[k], alpha=0.15, lw=0.8)
    ax.plot(t, X[idx].mean(axis=0), color="black", lw=2)
    ax.set_title(f"{CLASSES[k]} (n = {len(idx)})", color=colors[k], fontweight="bold")
for ax in axs[1]:
    ax.set_xlabel("time around R peak (ms)")
fig.suptitle("Real windows per class: thin = individual beats, thick = average")
fig.tight_layout()
fig.savefig("step3_class_beats.png", dpi=150)
print("saved step3_class_beats.png")
plt.show()
import os
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import wfdb

warnings.filterwarnings("ignore", category=DeprecationWarning)

DB_DIR = "mitdb"
PACED = {"102", "104", "107", "217"}
CLASSES = ["Normal", "S beat", "V beat", "F beat"]
SYMBOL_TO_CLASS = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
                   "A": 1, "a": 1, "J": 1, "S": 1,
                   "V": 2, "E": 2,
                   "F": 3}
MEANING = {"N": "normal beat", "L": "left bundle branch block beat",
           "R": "right bundle branch block beat", "e": "atrial escape beat",
           "j": "nodal (junctional) escape beat", "A": "atrial premature beat",
           "a": "aberrated atrial premature beat", "J": "nodal (junctional) premature beat",
           "S": "supraventricular premature beat", "V": "premature ventricular contraction",
           "E": "ventricular escape beat", "F": "fusion of ventricular and normal beat"}

records = sorted(f[:-4] for f in os.listdir(DB_DIR) if f.endswith(".dat"))
used = [r for r in records if r not in PACED]

# ---- count every mapped symbol, overall and per record
by_symbol = Counter()
M = np.zeros((len(used), 4), dtype=int)            # rows = records, columns = classes
for i, r in enumerate(used):
    ann = wfdb.rdann(f"{DB_DIR}/{r}", "atr")
    for sym in ann.symbol:
        if sym in SYMBOL_TO_CLASS:
            by_symbol[sym] += 1
            M[i, SYMBOL_TO_CLASS[sym]] += 1

# ---- 1. the label dictionary
print("label encoding (what y contains):")
for k, name in enumerate(CLASSES):
    print(f"  {k} = {name}")

# ---- 2. symbol -> class table with real counts
print(f"\n{'symbol':7s}{'class':9s}{'count':>8s}  meaning")
for sym in sorted(SYMBOL_TO_CLASS, key=lambda s: (SYMBOL_TO_CLASS[s], -by_symbol[s])):
    print(f"{sym:7s}{CLASSES[SYMBOL_TO_CLASS[sym]]:9s}{by_symbol[sym]:8d}  {MEANING[sym]}")

# ---- 3. consistency check against beats.npz
totals = M.sum(axis=0)
print("\nclass totals from the raw annotations:", dict(zip(CLASSES, totals.tolist())))
if os.path.exists("beats.npz"):
    y = np.load("beats.npz")["y"]
    in_npz = np.bincount(y, minlength=4)
    print("class totals inside beats.npz        :", dict(zip(CLASSES, in_npz.tolist())))
    print("difference (beats lost at the edges)  :", dict(zip(CLASSES, (totals - in_npz).tolist())))
else:
    print("beats.npz not found: run the Step 3 script first to enable this check")

# ---- 4. where do the rare beats live?
print("\nrecords containing at least one beat of each class (out of", len(used), "):")
for k, name in enumerate(CLASSES):
    print(f"  {name:7s} {(M[:, k] > 0).sum():3d} records")
for k in (1, 2, 3):
    order = np.argsort(-M[:, k])[:3]
    share = M[order, k].sum() / M[:, k].sum()
    top = ", ".join(f"{used[i]} ({M[i, k]})" for i in order)
    print(f"  top 3 records hold {share:.0%} of {CLASSES[k]}s: {top}")

# ---- 5. save a table and a heatmap
np.savetxt("label_counts_by_record.csv", np.column_stack([np.array(used, dtype=object), M]),
           delimiter=",", fmt="%s", header="record," + ",".join(CLASSES), comments="")
fig, ax = plt.subplots(figsize=(6, 11))
ax.imshow(np.log10(M + 1), cmap="Blues", aspect="auto")
ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES)
ax.set_yticks(range(len(used))); ax.set_yticklabels(used, fontsize=7)
for i in range(M.shape[0]):
    for j in range(4):
        v = np.log10(M[i, j] + 1)
        ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=6.5,
                color="white" if v > 2.2 else "black")
ax.set_title("Beats per record and class (colour = log scale)")
fig.tight_layout()
fig.savefig("step5_label_map.png", dpi=150)
print("\nsaved label_counts_by_record.csv and step5_label_map.png")
plt.show()
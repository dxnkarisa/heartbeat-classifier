import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split

CLASSES = ["Normal", "S beat", "V beat", "F beat"]
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

data = np.load("beats.npz")
y, rec = data["y"], data["rec"]
idx = np.arange(len(y))

# split A: random by beat (stratified so each class appears on both sides)
b_train, b_test = train_test_split(idx, test_size=0.25, stratify=y, random_state=42)
# split B: by patient (DS1 trains, DS2 tests)
p_train = np.where(np.isin(rec, DS1))[0]
p_test = np.where(np.isin(rec, DS2))[0]

# safety checks
assert len(set(b_train) & set(b_test)) == 0
assert len(set(p_train) & set(p_test)) == 0
assert not (set(rec[p_train]) & set(rec[p_test])), "a patient appears on both sides!"


def weights(labels):
    c = np.bincount(labels, minlength=4).astype(float)
    return c, len(labels) / (4 * np.maximum(c, 1))


def report(name, tr, te):
    ctr, wtr = weights(y[tr])
    cte = np.bincount(y[te], minlength=4)
    seen = np.isin(rec[te], np.unique(rec[tr])).mean()
    print(f"\n===== {name} =====")
    print(f"train {len(tr)} beats from {len(set(rec[tr]))} records | "
          f"test {len(te)} beats from {len(set(rec[te]))} records")
    print(f"records on BOTH sides: {len(set(rec[tr]) & set(rec[te]))}")
    print(f"test beats whose patient was seen in training: {seen:.0%}")
    print(f"{'class':8s}{'train':>8s}{'test':>8s}{'weight (from train)':>22s}")
    for k, c in enumerate(CLASSES):
        print(f"{c:8s}{int(ctr[k]):8d}{int(cte[k]):8d}{wtr[k]:22.2f}")
    for k in (1, 2, 3):
        for side, ids in (("train", tr), ("test", te)):
            r_top, n_top = Counter(rec[ids][y[ids] == k]).most_common(1)[0]
            tot = int((y[ids] == k).sum())
            print(f"  {CLASSES[k]} {side}: record {r_top} supplies {n_top / tot:.0%} ({n_top} of {tot})")
    return wtr


w_beat = report("A: split by BEAT", b_train, b_test)
w_pat = report("B: split by PATIENT (DS1 train / DS2 test)", p_train, p_test)

np.savez("splits.npz", beat_train=b_train, beat_test=b_test, patient_train=p_train,
         patient_test=p_test, w_beat=w_beat, w_patient=w_pat)
print("\nsaved splits.npz")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (title, tr, te) in zip(axs, [("Split by beat", b_train, b_test),
                                     ("Split by patient", p_train, p_test)]):
    x = np.arange(4)
    ax.bar(x - 0.2, np.bincount(y[tr], minlength=4), 0.4, color="#5A6275", label="train")
    ax.bar(x + 0.2, np.bincount(y[te], minlength=4), 0.4, color="#2CB5A0", label="test")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(CLASSES)
    ax.set_title(title, fontsize=10, fontweight="bold"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("beats (log scale)")
fig.tight_layout()
fig.savefig("split.png", dpi=150)
print("saved split.png")
plt.close(fig)
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from model import CLASSES, BeatCNN

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]          # weight strength: 0 = plain loss, 1 = full weights
BATCH, LR = 256, 1e-3

data = np.load("beats.npz")
split = np.load("splits.npz")
X, y = data["X"], data["y"]
tr, te = split["patient_train"], split["patient_test"]
base = split["w_patient"]

Xtr, ytr = torch.from_numpy(X[tr]).unsqueeze(1), torch.from_numpy(y[tr])
Xte, yte = torch.from_numpy(X[te]).unsqueeze(1), y[te]


def run(alpha):
    torch.manual_seed(0)
    model = BeatCNN()
    w = torch.tensor(base ** alpha, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        if ep % 5 == 0 or ep == EPOCHS:
            print(f"    alpha {alpha}: epoch {ep}/{EPOCHS} ({time.time() - t0:.0f}s)")
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 2048):
            preds.append(model(Xte[i:i + 2048]).argmax(1))
    pred = torch.cat(preds).numpy()
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=range(4), zero_division=0)
    return {"alpha": alpha, "weights": (base ** alpha).round(2).tolist(),
            "accuracy": float((pred == yte).mean()), "recall": r.tolist(),
            "precision": p.tolist(), "macro_f1": float(f.mean())}


results = []
for a in ALPHAS:
    print(f"\n=== weight strength alpha = {a}  (weights {np.round(base ** a, 2).tolist()}) ===")
    results.append(run(a))

print("\n================ SWEEP RESULTS (patient split, test set) ================")
print(f"{'alpha':>6s}{'acc':>7s} | {'recall: N':>10s}{'S':>7s}{'V':>7s}{'F':>7s} | "
      f"{'prec: S':>8s}{'V':>7s}{'F':>7s} | {'macroF1':>8s}")
for r in results:
    rc, pr = r["recall"], r["precision"]
    print(f"{r['alpha']:6.2f}{r['accuracy']:7.1%} | {rc[0]:10.1%}{rc[1]:7.1%}{rc[2]:7.1%}{rc[3]:7.1%} | "
          f"{pr[1]:8.1%}{pr[2]:7.1%}{pr[3]:7.1%} | {r['macro_f1']:8.3f}")
print("\nweights used at each alpha (Normal, S, V, F):")
for r in results:
    print(f"  alpha {r['alpha']:4.2f}: {r['weights']}")

json.dump(results, open("sweep_results.json", "w"), indent=2)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
colors = ["#2E75B6", "#ED7D31", "#C00000", "#7030A0"]
al = [r["alpha"] for r in results]
for k, c in enumerate(CLASSES):
    axs[0].plot(al, [100 * r["recall"][k] for r in results], marker="o", color=colors[k], label=c)
    if k > 0:
        axs[1].plot(al, [100 * r["precision"][k] for r in results], marker="o", color=colors[k], label=c)
axs[0].set_title("Recall by weight strength", fontsize=10, fontweight="bold")
axs[1].set_title("Precision by weight strength", fontsize=10, fontweight="bold")
for ax in axs:
    ax.set_xlabel("alpha (0 = plain loss, 1 = full weights)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("%")
fig.tight_layout()
fig.savefig("sweep.png", dpi=150)
plt.close(fig)
print("\nsaved sweep_results.json and sweep.png")
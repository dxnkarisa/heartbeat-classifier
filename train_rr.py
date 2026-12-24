import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["Normal", "S beat", "V beat", "F beat"]
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
ALPHAS = [0.0, 0.5]                      # 0 = plain loss, 0.5 = square-root class weights
BATCH, LR = 256, 1e-3

data = np.load("beats_rr.npz")
split = np.load("splits.npz")
X, y, RR = data["X"], data["y"], data["rr"]
tr, te = split["patient_train"], split["patient_test"]
base = split["w_patient"]
yte = y[te]

# standardise the timing features using the TRAINING beats only
mu, sd = RR[tr].mean(axis=0), RR[tr].std(axis=0) + 1e-8
RRn = ((RR - mu) / sd).astype(np.float32)

Xtr, Rtr, ytr = torch.from_numpy(X[tr]).unsqueeze(1), torch.from_numpy(RRn[tr]), torch.from_numpy(y[tr])
Xte, Rte = torch.from_numpy(X[te]).unsqueeze(1), torch.from_numpy(RRn[te])


def scores(pred):
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=range(4), average=None, zero_division=0)
    return {"accuracy": float((pred == yte).mean()), "recall": r.tolist(),
            "precision": p.tolist(), "macro_f1": float(f.mean())}


class BeatCNNRR(nn.Module):
    """Same 1D CNN as before, plus a small network for the 4 timing features, joined at the end."""

    def __init__(self):
        super().__init__()

        def block(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2),
                                 nn.BatchNorm1d(cout), nn.ReLU(), nn.MaxPool1d(2))

        self.features = nn.Sequential(block(1, 16, 7), block(16, 32, 5), block(32, 64, 3),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.rr = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 + 16, 4))

    def forward(self, x, r):
        return self.head(torch.cat([self.features(x), self.rr(r)], dim=1))


def run_cnn(alpha):
    torch.manual_seed(0)
    model = BeatCNNRR()
    print(f"  trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(base ** alpha, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(Xtr, Rtr, ytr), batch_size=BATCH, shuffle=True)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, rb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb, rb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if ep % 5 == 0 or ep == EPOCHS:
            print(f"    alpha {alpha}: epoch {ep}/{EPOCHS}  loss {total / len(Xtr):.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 2048):
            preds.append(model(Xte[i:i + 2048], Rte[i:i + 2048]).argmax(1))
    torch.save(model.state_dict(), f"beatcnn_rr_alpha{alpha}.pt")
    return scores(torch.cat(preds).numpy())


results = {}

# 1. timing features alone (no waveform at all): how much does rhythm explain?
print("Timing features only (gradient boosting, no waveform)...")
for alpha in ALPHAS:
    cw = {k: float(base[k] ** alpha) for k in range(4)}
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0, class_weight=cw)
    clf.fit(RR[tr], y[tr])
    results[f"RR only, alpha {alpha}"] = scores(clf.predict(RR[te]))

# 2. waveform CNN + timing features
for alpha in ALPHAS:
    print(f"\nWaveform CNN + timing features, alpha {alpha}")
    results[f"CNN + RR, alpha {alpha}"] = run_cnn(alpha)

# reference row: the waveform-only plain-loss model from your sweep (alpha 0)
results["reference: waveform only, plain"] = {
    "accuracy": 0.938, "recall": [0.988, 0.014, 0.892, 0.0],
    "precision": [None, 0.145, 0.851, 0.0], "macro_f1": 0.466}

print("\n================ RESULTS (patient split, test set) ================")
print(f"{'model':36s}{'acc':>7s} | {'rec N':>7s}{'S':>7s}{'V':>7s}{'F':>7s} | {'prec S':>7s}{'V':>7s}{'F':>7s} | {'mF1':>6s}")
for name, r in results.items():
    rc, pr = r["recall"], r["precision"]
    print(f"{name:36s}{r['accuracy']:7.1%} | {rc[0]:7.1%}{rc[1]:7.1%}{rc[2]:7.1%}{rc[3]:7.1%} | "
          f"{pr[1]:7.1%}{pr[2]:7.1%}{pr[3]:7.1%} | {r['macro_f1']:6.3f}")
json.dump(results, open("results_rr.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(9, 4))
show = ["reference: waveform only, plain", "RR only, alpha 0.0", "CNN + RR, alpha 0.0", "CNN + RR, alpha 0.5"]
colors = ["#5A6275", "#ED7D31", "#2E75B6", "#2CB5A0"]
for j, (name, col) in enumerate(zip(show, colors)):
    ax.bar(np.arange(4) + (j - 1.5) * 0.2, [100 * v for v in results[name]["recall"]], 0.2, color=col, label=name)
ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES); ax.set_ylabel("recall (%)")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Does adding rhythm (RR interval) information help? Recall on unseen patients", fontsize=10)
fig.tight_layout()
fig.savefig("results_rr.png", dpi=150)
plt.close(fig)
print("\nsaved results_rr.json and results_rr.png")
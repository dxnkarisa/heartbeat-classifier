import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from model import CLASSES, BeatCNN

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "patient"      # "patient" or "beat"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
BATCH, LR = 256, 1e-3

data = np.load("beats.npz")
split = np.load("splits.npz")
X, y = data["X"], data["y"]
tr, te = split[f"{SPLIT}_train"], split[f"{SPLIT}_test"]
weights = split[f"w_{SPLIT}"]                        # computed from the training side only

Xtr, ytr = torch.from_numpy(X[tr]).unsqueeze(1), torch.from_numpy(y[tr])
Xte, yte = torch.from_numpy(X[te]).unsqueeze(1), y[te]
print(f"split: {SPLIT} | train {len(tr)} beats | test {len(te)} beats | epochs {EPOCHS}")
print("class weights used by the weighted model:", dict(zip(CLASSES, np.round(weights, 2).tolist())))
print(f"always-normal accuracy on the test set: {(yte == 0).mean():.1%}\n")


def train(class_weights, label):
    torch.manual_seed(0)                              # same start for both runs: a fair comparison
    model = BeatCNN()
    w = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)
    losses, t0 = [], time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        losses.append(total / len(Xtr))
        print(f"  [{label}] epoch {ep:2d}/{EPOCHS}  loss {losses[-1]:.4f}  ({time.time() - t0:.0f}s)")
    return model, losses


def evaluate(model):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 2048):
            preds.append(model(Xte[i:i + 2048]).argmax(1))
    pred = torch.cat(preds).numpy()
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=range(4), zero_division=0)
    return {"accuracy": float((pred == yte).mean()),
            "recall": dict(zip(CLASSES, map(float, r))),
            "precision": dict(zip(CLASSES, map(float, p))),
            "f1": dict(zip(CLASSES, map(float, f))),
            "confusion": confusion_matrix(yte, pred, labels=range(4)).tolist()}


print("Training with PLAIN loss...")
m_plain, loss_plain = train(None, "plain")
res_plain = evaluate(m_plain)
print("\nTraining with CLASS-WEIGHTED loss...")
m_weighted, loss_weighted = train(weights, "weighted")
res_weighted = evaluate(m_weighted)

# ---- comparison
print(f"\n================ RESULTS ({SPLIT} split, final epoch, test set) ================")
print(f"accuracy: plain {res_plain['accuracy']:.1%} | weighted {res_weighted['accuracy']:.1%}")
print(f"\n{'class':8s}{'recall plain':>14s}{'recall weighted':>17s}{'change':>9s}"
      f"{'prec plain':>13s}{'prec weighted':>15s}")
for c in CLASSES:
    rp, rw = res_plain["recall"][c], res_weighted["recall"][c]
    print(f"{c:8s}{rp:14.1%}{rw:17.1%}{(rw - rp) * 100:+8.1f}pp"
          f"{res_plain['precision'][c]:13.1%}{res_weighted['precision'][c]:15.1%}")
for name, res in (("plain", res_plain), ("weighted", res_weighted)):
    print(f"\nconfusion matrix, {name} (rows = true, columns = predicted: {CLASSES}):")
    print(np.array(res["confusion"]))

rare = CLASSES[1:]
mean_plain = 100 * np.mean([res_plain["recall"][c] for c in rare])
mean_weighted = 100 * np.mean([res_weighted["recall"][c] for c in rare])
print("\n--- numbers for your resume line ---")
print(f"labelled beats in the dataset: {len(y)} | beats trained on: {len(tr)}")
print(f"mean recall on the rare classes (S, V, F): {mean_plain:.0f}% -> {mean_weighted:.0f}%")

# ---- save
out = {"split": SPLIT, "epochs": EPOCHS, "n_beats": int(len(y)), "n_train": int(len(tr)),
       "plain": res_plain, "weighted": res_weighted,
       "rare_mean_recall_plain": mean_plain, "rare_mean_recall_weighted": mean_weighted,
       "loss_plain": loss_plain, "loss_weighted": loss_weighted}
json.dump(out, open(f"results_{SPLIT}.json", "w"), indent=2)
torch.save(m_plain.state_dict(), f"beatcnn_plain_{SPLIT}.pt")
torch.save(m_weighted.state_dict(), f"beatcnn_weighted_{SPLIT}.pt")

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
axs[0].plot(range(1, EPOCHS + 1), loss_plain, marker="o", color="#5A6275", label="plain")
axs[0].plot(range(1, EPOCHS + 1), loss_weighted, marker="o", color="#2CB5A0", label="weighted")
axs[0].set_xlabel("epoch"); axs[0].set_ylabel("training loss"); axs[0].legend(frameon=False)
axs[0].set_title("Training loss (scales differ, so compare shapes, not heights)", fontsize=9)
x = np.arange(4)
axs[1].bar(x - 0.2, [100 * res_plain["recall"][c] for c in CLASSES], 0.4, color="#5A6275", label="plain")
axs[1].bar(x + 0.2, [100 * res_weighted["recall"][c] for c in CLASSES], 0.4, color="#2CB5A0", label="weighted")
axs[1].set_xticks(x); axs[1].set_xticklabels(CLASSES); axs[1].set_ylabel("recall (%)")
axs[1].set_ylim(0, 105); axs[1].legend(frameon=False)
axs[1].set_title(f"Recall per class, {SPLIT} split", fontsize=9)
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"results_{SPLIT}.png", dpi=150)
plt.close(fig)
print(f"\nsaved results_{SPLIT}.json, results_{SPLIT}.png and the two model files")

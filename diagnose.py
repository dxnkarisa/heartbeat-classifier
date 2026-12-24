import warnings

import numpy as np
import torch
import wfdb

from model import BeatCNN, CLASSES

warnings.filterwarnings("ignore", category=DeprecationWarning)

data = np.load("beats.npz")
split = np.load("splits.npz")
X, y, rec = data["X"], data["y"], data["rec"]
te = split["patient_test"]
Xte = torch.from_numpy(X[te]).unsqueeze(1)
yte, rte = y[te], rec[te]


def predict(path):
    m = BeatCNN()
    m.load_state_dict(torch.load(path))
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 2048):
            out.append(m(Xte[i:i + 2048]).argmax(1))
    return torch.cat(out).numpy()


p_plain = predict("beatcnn_plain_patient.pt")
p_weighted = predict("beatcnn_weighted_patient.pt")

rows = []
for r in sorted(set(rte)):
    normal = (rte == r) & (yte == 0)
    n = int(normal.sum())
    lead = wfdb.rdheader(f"mitdb/{r}").sig_name[0]
    rows.append((r, lead, n, int((p_plain[normal] != 0).sum()), int((p_weighted[normal] != 0).sum())))

rows.sort(key=lambda t: -t[4])
print("false alarms = Normal beats the model labelled as abnormal\n")
print(f"{'record':8s}{'lead 1':>8s}{'normal':>8s}{'plain FA':>10s}{'plain %':>9s}{'wtd FA':>9s}{'wtd %':>8s}")
for r, lead, n, fp, fw in rows:
    if n:
        print(f"{r:8s}{lead:>8s}{n:8d}{fp:10d}{fp / n:9.0%}{fw:9d}{fw / n:8.0%}")

total_fa = sum(t[4] for t in rows)
top3 = sum(t[4] for t in rows[:3])
print(f"\nweighted model false alarms in total: {total_fa}")
print(f"top 3 records account for {top3 / total_fa:.0%} of them: {[t[0] for t in rows[:3]]}")

# lead check across ALL 44 used records
paced = {"102", "104", "107", "217"}
all_recs = sorted(set(rec))
odd = [(r, wfdb.rdheader(f"mitdb/{r}").sig_name) for r in all_recs
       if wfdb.rdheader(f"mitdb/{r}").sig_name[0] != "MLII"]
print("\nrecords (of", len(all_recs), "used) whose FIRST channel is not MLII:")
print(odd or "none")
import os
import warnings

import numpy as np
import wfdb

warnings.filterwarnings("ignore", category=DeprecationWarning)

DB_DIR = "mitdb"
FS = 360
HALF = 90
PACED = {"102", "104", "107", "217"}
SYMBOL_TO_CLASS = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
                   "A": 1, "a": 1, "J": 1, "S": 1,
                   "V": 2, "E": 2,
                   "F": 3}
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")        # every annotation that is a heartbeat

records = sorted(f[:-4] for f in os.listdir(DB_DIR) if f.endswith(".dat"))
used = [r for r in records if r not in PACED]

X, y, rec_ids, RR = [], [], [], []

for r in used:
    rec_obj = wfdb.rdrecord(f"{DB_DIR}/{r}")
    signal = rec_obj.p_signal[:, rec_obj.sig_name.index("MLII")]     # MLII lead, chosen by name
    ann = wfdb.rdann(f"{DB_DIR}/{r}", "atr")

    # timing of ALL heartbeats in this record (used only for neighbour distances)
    bp = np.array([p for p, s in zip(ann.sample, ann.symbol) if s in BEAT_SYMBOLS])
    rr = np.diff(bp) / FS                                            # seconds between neighbouring beats

    for pos, sym in zip(ann.sample, ann.symbol):
        if sym not in SYMBOL_TO_CLASS:
            continue
        if pos - HALF < 0 or pos + HALF > len(signal):
            continue
        w = signal[pos - HALF: pos + HALF]
        if np.isnan(w).any():
            continue

        k = int(np.searchsorted(bp, pos))                            # index of this beat among all beats
        prev_rr = rr[k - 1] if k > 0 else None
        next_rr = rr[k] if k < len(rr) else None
        if prev_rr is None:
            prev_rr = next_rr if next_rr is not None else 0.8
        if next_rr is None:
            next_rr = prev_rr
        history = rr[max(0, k - 11): k - 1]                          # up to 10 intervals before prev_rr
        local = history.mean() if len(history) else prev_rr
        feats = [prev_rr, next_rr, min(prev_rr / local, 3.0), min(next_rr / local, 3.0)]

        X.append((w - w.mean()) / (w.std() + 1e-8))
        y.append(SYMBOL_TO_CLASS[sym])
        rec_ids.append(r)
        RR.append(feats)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
RR = np.array(RR, dtype=np.float32)
rec_ids = np.array(rec_ids)

print("beats kept:", len(y), "| window shape:", X.shape, "| rr feature shape:", RR.shape)

# the order must match beats.npz exactly, so splits.npz can be reused
if os.path.exists("beats.npz"):
    old = np.load("beats.npz")
    same = len(old["y"]) == len(y) and (old["y"] == y).all() and (old["rec"] == rec_ids).all()
    print("same beats in the same order as beats.npz:", same)
    assert same, "order differs from beats.npz: re-run split.py on beats_rr.npz instead"

names = ["rr_prev (s)", "rr_next (s)", "prev / local mean", "next / local mean"]
print(f"\n{'class':8s}" + "".join(f"{n:>20s}" for n in names))
for k, c in enumerate(["Normal", "S beat", "V beat", "F beat"]):
    m = RR[y == k].mean(axis=0)
    print(f"{c:8s}" + "".join(f"{v:20.3f}" for v in m))

np.savez_compressed("beats_rr.npz", X=X, y=y, rec=rec_ids, rr=RR)
print("\nsaved beats_rr.npz")
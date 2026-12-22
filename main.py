import os
from collections import Counter

import wfdb

DB_DIR = "mitdb"

# 1. Check every record opens and has a complete signal
records = sorted(f[:-4] for f in os.listdir(DB_DIR) if f.endswith(".dat"))
print(f"records on disk: {len(records)} (expected 48)")

lengths, bad, symbols = {}, [], Counter()
for r in records:
    try:
        rec = wfdb.rdrecord(f"{DB_DIR}/{r}")
        ann = wfdb.rdann(f"{DB_DIR}/{r}", "atr")
        lengths[r] = rec.sig_len
        if r not in {"102", "104", "107", "217"}:      # paced records excluded
            symbols.update(ann.symbol)
    except Exception as e:
        bad.append((r, str(e)[:80]))

common = Counter(lengths.values()).most_common(1)[0][0]
short = [r for r, n in lengths.items() if n != common]
print("signal length (samples) shared by most records:", common)
print("records with a different length:", short or "none")
print("records that failed to open    :", bad or "none")

# 2. Preview the class imbalance on the 44 usable records
CLASS = {"N": "Normal", "L": "Normal", "R": "Normal", "e": "Normal", "j": "Normal",
         "A": "S beat", "a": "S beat", "J": "S beat", "S": "S beat",
         "V": "V beat", "E": "V beat", "F": "F beat"}
totals = Counter()
for sym, n in symbols.items():
    if sym in CLASS:
        totals[CLASS[sym]] += n
beats = sum(totals.values())
print(f"\nlabelled beats in the 4 classes: {beats}")
for name in ["Normal", "S beat", "V beat", "F beat"]:
    print(f"  {name:7s} {totals[name]:6d}  ({totals[name] / beats:.1%})")
print("\nannotation symbols NOT used (cleaned out later):",
      {s: n for s, n in symbols.items() if s not in CLASS})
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
    rec_obj = wfdb.rdrecord(f"{DB_DIR}/{r}")
    signal = rec_obj.p_signal[:, rec_obj.sig_name.index("MLII")]   # always the MLII lead   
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

# ============================================================
# FOUR SEPARATE AND DETAILED ECG CLASS VISUALIZATIONS
# ============================================================

rng = np.random.default_rng(0)

# Time axis in milliseconds
t = np.arange(-HALF, HALF) / FS * 1000

# Class colours
colors = ["#2E75B6", "#ED7D31", "#C00000", "#7030A0"]

# Generate one graph for each heartbeat class
for k, name in enumerate(CLASSES):

    # Find all heartbeat samples belonging to this class
    idx = np.where(y == k)[0]

    # Skip empty classes
    if len(idx) == 0:
        print(f"No samples available for {name}")
        continue

    # Randomly select up to 40 individual heartbeats
    selected = rng.choice(
        idx,
        size=min(40, len(idx)),
        replace=False
    )

    # Calculate average and standard deviation
    mean_beat = X[idx].mean(axis=0)
    std_beat = X[idx].std(axis=0)

    # Create a separate figure
    fig, ax = plt.subplots(figsize=(13, 7))

    # Plot individual heartbeat waveforms
    for j, beat_index in enumerate(selected):
        ax.plot(
            t,
            X[beat_index],
            color=colors[k],
            alpha=0.20,
            linewidth=1,
            label="Individual heartbeats" if j == 0 else None
        )

    # Plot standard deviation region
    ax.fill_between(
        t,
        mean_beat - std_beat,
        mean_beat + std_beat,
        color=colors[k],
        alpha=0.15,
        label="Mean ± 1 standard deviation"
    )

    # Plot average waveform
    ax.plot(
        t,
        mean_beat,
        color="black",
        linewidth=2.5,
        label="Average heartbeat",
        zorder=5
    )

    # Mark R peak
    ax.axvline(
        x=0,
        color="red",
        linestyle="--",
        linewidth=1.3,
        label="R peak"
    )

    # Horizontal zero reference
    ax.axhline(
        y=0,
        color="grey",
        linestyle=":",
        linewidth=1
    )

    # Titles and axis labels
    ax.set_title(
        f"{name} Heartbeat Waveform\n"
        f"Total samples: {len(idx):,}",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Time around R peak (milliseconds)",
        fontsize=12
    )

    ax.set_ylabel(
        "Normalized ECG Amplitude",
        fontsize=12
    )

    # Major grid lines
    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.8,
        alpha=0.5
    )

    # Minor grid lines
    ax.minorticks_on()

    ax.grid(
        True,
        which="minor",
        linestyle=":",
        linewidth=0.5,
        alpha=0.25
    )

    # Set axis limits
    ax.set_xlim(t[0], t[-1])

    # Improve tick appearance
    ax.tick_params(
        axis="both",
        labelsize=10
    )

    # Add legend
    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True
    )

    # Improve layout
    fig.tight_layout()

    # Save each graph separately at 300 DPI
    filename = f"classbeats_{name.lower().replace(' ', '_')}.png"

    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved {filename}")

    # Display graph
    plt.show()

    plt.close(fig)

print("\nAll four ECG graphs generated successfully.")

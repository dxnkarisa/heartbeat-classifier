import json
import matplotlib.pyplot as plt
from mitbih_plots import plot_results, CLASSES

with open("results_patient.json") as f:
    results = json.load(f)

fig = plot_results(
    results["loss_plain"],
    results["loss_weighted"],
    results["plain"],
    results["weighted"],
    CLASSES,
    "patient"
)

plt.show()
plt.close(fig)
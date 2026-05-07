import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

with open("metrics.json") as f:
    data = json.load(f)

names = [d.get("model_name") or d.get("model") for d in data]
metrics = ["MRR", "nDCG@10", "recall@10", "recall@100"]

x = np.arange(len(metrics))
width = 0.8 / len(data)

HATCHES = {"single_vector": "", "colbert": "//"}

fig, ax = plt.subplots(figsize=(10, 6))
for i, d in enumerate(data):
    values = [d[m] for m in metrics]
    offset = (i - (len(data) - 1) / 2) * width
    hatch = HATCHES.get(d.get("type"), "")
    label = f"{names[i]} [{d.get('type', '?')}]"
    bars = ax.bar(x + offset, values, width, label=label,
                  hatch=hatch, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylabel("Score")
ax.set_title("Retrieval Metrics by Model")
ax.set_ylim(0, 1.05)
model_legend = ax.legend(loc="lower right", fontsize=8)
ax.add_artist(model_legend)
type_handles = [
    Patch(facecolor="white", edgecolor="black", hatch="", label="single vector"),
    Patch(facecolor="white", edgecolor="black", hatch="//", label="multi vector (colbert)"),
]
ax.legend(handles=type_handles, loc="upper left", fontsize=8, title="vector type")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("metrics.png", dpi=150)
plt.show()

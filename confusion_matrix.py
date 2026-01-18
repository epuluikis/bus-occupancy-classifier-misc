import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

JSON_PATH = "confusion_matrix.json"
OUT_DIR = Path("confusion_matrices")
OUT_DIR.mkdir(exist_ok=True)

FIGSIZE = (5.2, 5.2)
CMAP = "Blues"
VALUE_FORMAT = "{:.2f}"

STRATEGY_TITLES = {
    "multiclass": "Daugialypė klasifikacija",
    "ordinal_coral": "Ordinalinė klasifikacija",
    "ordinal_regression": "Ordinalinė regresija",
}

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

labels = data["labels"]
matrices = data["matrices"]

vmin = 0.0
vmax = max(
    max(max(row) for row in m["matrix"])
    for m in matrices
)

for m in matrices:
    strategy = m["strategy"]
    model = m["model"]
    cm = np.array(m["matrix"])

    fig, ax = plt.subplots(figsize=FIGSIZE)

    im = ax.imshow(cm, cmap=CMAP, vmin=vmin, vmax=vmax)

    ax.set_title(
        f"{STRATEGY_TITLES[strategy]}\n{model}",
        fontsize=11,
        pad=6
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    ax.set_xlabel("Prognozuota klasė", fontsize=9)
    ax.set_ylabel("Tikroji klasė", fontsize=9)

    # Cell values
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j, i,
                VALUE_FORMAT.format(val),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if val > vmax * 0.6 else "black",
            )

    # Remove extra whitespace
    plt.tight_layout(pad=0.4)

    safe_model = model.lower().replace(" ", "_")
    filename = OUT_DIR / f"{strategy}_{safe_model}.png"

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {filename}")

fig, ax = plt.subplots(figsize=(1, 4.2))

norm = plt.Normalize(vmin=vmin, vmax=vmax)
cb = plt.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
    cax=ax
)

cb.set_label("Santykinė dalis", fontsize=10, labelpad=12)
cb.ax.tick_params(labelsize=9)

plt.tight_layout(pad=0.2)
plt.savefig(OUT_DIR / "colorbar.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved: colorbar.png")

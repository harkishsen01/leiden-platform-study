"""Figure 1 of the paper: cells assigned differently, platform change against seed change."""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("sweep_results.json"))["pbmc"]
c = json.load(open("seed_control.json"))
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(5.2, 2.8))
rs, rng = (0.5, 1.0, 2.0), np.random.default_rng(1)
for i, r in enumerate(rs):
    a = np.array([x["moved"] for x in d if x["res"] == r]) / 2700 * 100
    b = np.array([x["moved"] for x in c if x["res"] == r]) / 2700 * 100
    for off, v, col, lab in ((-0.17, a, "#1f5fa8", "Same seed, other operating system"),
                             (0.17, b, "#b05a1f", "Same operating system, other seed")):
        ax.scatter(i + off + rng.uniform(-0.06, 0.06, len(v)), v, s=9, color=col, alpha=0.7,
                   label=lab if i == 0 else None, linewidths=0)
        ax.hlines(np.median(v), i + off - 0.12, i + off + 0.12, color=col, lw=1.6)
ax.set_xticks(range(3), [f"resolution {r}" for r in rs])
ax.set_ylabel("Cells assigned differently (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig("fig_moved.pdf")

"""Draw Figure 1: my learning curves on the Turn game next to the paper's values.

Reads   results/my_results.csv  and  results/paper_values.csv
Writes  fig1.pdf (vector, 3.5 in wide = one IEEE column) and fig1_gray.png (grayscale check)

Usage:  python make_figure.py
"""
import csv
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "serif",
    "pdf.fonttype": 42,
})

# Okabe-Ito colourblind-safe palette; line style and marker also differ for grayscale.
STYLE = {
    "QMIX":       {"color": "#E69F00", "ls": "--", "marker": "s", "hatch": "//"},
    "QMIX (CIA)": {"color": "#0072B2", "ls": "-",  "marker": "^", "hatch": ".."},
}

runs = {}
with open("results/my_results.csv") as f:
    for r in csv.DictReader(f):
        step = round(int(r["t_env"]), -4)
        runs.setdefault(r["method"], {}).setdefault(step, []).append(float(r["test_return_mean"]))

paper = {}
with open("results/paper_values.csv") as f:
    for r in csv.DictReader(f):
        paper.setdefault(r["method"], []).append((int(r["t_env"]), float(r["paper_test_return"])))

fig, ax = plt.subplots(figsize=(3.5, 2.6))
for m, st in STYLE.items():
    steps = sorted(s for s, v in runs.get(m, {}).items() if len(v) == 3)
    mean = [statistics.mean(runs[m][s]) for s in steps]
    std = [statistics.stdev(runs[m][s]) for s in steps]
    x = [s / 1e6 for s in steps]
    ax.plot(x, mean, ls=st["ls"], color=st["color"], lw=1.3, label=f"{m}, ours")
    ax.fill_between(x, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)],
                    facecolor="none", edgecolor=st["color"], hatch=st["hatch"], lw=0, alpha=0.6)
    px = [t / 1e6 for t, _ in paper.get(m, []) if t <= max(steps, default=0) + 20000]
    py = [v for t, v in paper.get(m, []) if t <= max(steps, default=0) + 20000]
    ax.errorbar(px, py, yerr=3, fmt=st["marker"], mfc="white", mec="black", ecolor="black",
                ms=5, capsize=2, lw=0.8, label=f"{m}, paper")

ax.set_xlabel("Training steps (millions)")
ax.set_ylabel("Test return per episode")
ax.grid(True, lw=0.3, alpha=0.5)
# Early returns (down to about -200 in the first 50k steps) are cut off so the
# region where the methods differ is readable; the caption says so.
ax.set_ylim(-80, 30)
ax.set_xlim(0, 0.52)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False,
          handlelength=2.2, columnspacing=1.0)
fig.tight_layout()
plt.savefig("fig1.pdf", bbox_inches="tight")

# Grayscale check image.
plt.savefig("fig1_color.png", dpi=200, bbox_inches="tight")
try:
    from PIL import Image
    Image.open("fig1_color.png").convert("L").save("fig1_gray.png")
except ImportError:
    pass
print("saved fig1.pdf")

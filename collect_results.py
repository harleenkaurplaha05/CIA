"""Collect test returns from the sacred logs of the six Turn-game runs.

Reads   results/sacred/<run_id>/config.json and info.json
Writes  results/my_results.csv   (one row per method, seed and evaluation step)
        results/summary.csv      (mean and std over seeds, plus the paper value)

Usage:  python collect_results.py [T_MAX]   (default 500000)
"""
import csv
import glob
import json
import os
import statistics
import sys

T_MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 500000
SEEDS = {1, 2, 3}
METHODS = {"qmix_turn": "QMIX", "cia_grad_qmix_turn": "QMIX (CIA)"}
# Values read by eye from Fig. 4(b) of Liu et al. (AAAI 2023) at 0.5M steps;
# uncertainty about +/-3 return units. See results/paper_values.csv.
PAPER = {}
with open("results/paper_values.csv") as f:
    for row in csv.DictReader(f):
        PAPER[(row["method"], int(row["t_env"]))] = float(row["paper_test_return"])


def value(v):
    return v["value"] if isinstance(v, dict) else v


rows = []
for d in sorted(glob.glob("results/sacred/*/")):
    try:
        cfg = json.load(open(os.path.join(d, "config.json")))
        info = json.load(open(os.path.join(d, "info.json")))
    except (FileNotFoundError, json.JSONDecodeError):
        continue
    if cfg.get("name") not in METHODS or cfg.get("seed") not in SEEDS or cfg.get("t_max") != T_MAX:
        continue
    for t, r in zip(info["test_return_mean_T"], info["test_return_mean"]):
        rows.append({"method": METHODS[cfg["name"]], "seed": cfg["seed"],
                     "t_env": int(t), "test_return_mean": round(float(value(r)), 4)})

rows.sort(key=lambda r: (r["method"], r["seed"], r["t_env"]))
with open("results/my_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "seed", "t_env", "test_return_mean"])
    w.writeheader()
    w.writerows(rows)

# Evaluation steps are 100 + k*10000; group them to the nearest 10k.
summary = []
for m in METHODS.values():
    by_step = {}
    for r in rows:
        if r["method"] == m:
            by_step.setdefault(round(r["t_env"], -4), {})[r["seed"]] = r["test_return_mean"]
    for step, vals in sorted(by_step.items()):
        if len(vals) < len(SEEDS):
            continue
        v = list(vals.values())
        mean, std = statistics.mean(v), statistics.stdev(v)
        paper = PAPER.get((m, step))
        summary.append({"method": m, "t_env": step, "n_seeds": len(v),
                        "mean": round(mean, 2), "std": round(std, 2),
                        "paper": "" if paper is None else paper,
                        "diff_abs": "" if paper is None else round(mean - paper, 2)})

with open("results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "t_env", "n_seeds", "mean", "std", "paper", "diff_abs"])
    w.writeheader()
    w.writerows(summary)

print(f"{len(rows)} rows -> results/my_results.csv; {len(summary)} rows -> results/summary.csv")
for s in summary:
    if s["paper"] != "":
        print(s)

# Comparison table for the report. The last test evaluation the code logs is at
# 490,100 steps (tests run every 10k steps), which is compared with the paper at 0.5M.
# We also give the mean of the last five evaluations (0.45M-0.49M) per seed, which is
# less noisy than a single evaluation of 32 episodes.
def per_seed(method, lo, hi):
    out = {}
    for r in rows:
        if r["method"] == method and lo <= r["t_env"] <= hi:
            out.setdefault(r["seed"], []).append(r["test_return_mean"])
    return [statistics.mean(v) for v in out.values()]


comp = []
for m in METHODS.values():
    for label, lo, hi, pstep in [("0.25M", 250000, 250100, 250000),
                                 ("0.49M (last eval)", 490000, 490100, 500000),
                                 ("0.45-0.49M (mean of 5 evals)", 450000, 490100, 500000)]:
        v = per_seed(m, lo, hi)
        if len(v) < len(SEEDS):
            continue
        mean, std = statistics.mean(v), statistics.stdev(v)
        p = PAPER.get((m, pstep))
        comp.append({"metric": f"Test return, {m}, {label}", "paper": p,
                     "mine_mean": round(mean, 2), "mine_std": round(std, 2),
                     "diff_abs": round(mean - p, 2),
                     "diff_pct": round(100 * (mean - p) / abs(p), 1) if p else ""})

with open("results/comparison.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["metric", "paper", "mine_mean", "mine_std", "diff_abs", "diff_pct"])
    w.writeheader()
    w.writerows(comp)
for c in comp:
    print(c)

"""Redraw the PolitiFact routing scenario using the latest main five-seed runs."""
import json
import os
from pathlib import Path
from math import comb, fsum, isclose

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import numpy as np


root = Path(__file__).resolve().parent
record = root / "routing_politifact_inputs.json"
runs = json.loads(record.read_text(encoding="utf-8"))
assert {run["seed"] for run in runs} == {4, 42, 999, 1314, 2024}
assert {run["test_n"] for run in runs} == {99}
n = runs[0]["test_n"]
def macro_f1(tp, tn, fp, fn):
    fake_f1 = 2 * tp / (2 * tp + fp + fn)
    real_f1 = 2 * tn / (2 * tn + fp + fn)
    return (fake_f1 + real_f1) / 2


def recover_confusion_counts(run):
    report = run["class_report_printed"]
    fake, real = report["fake"], report["real"]
    tp = round(fake["support"] * fake["recall"])
    tn = round(real["support"] * real["recall"])
    fn = fake["support"] - tp
    fp = real["support"] - tn
    assert (tp + tn + fp + fn) == n
    assert round(tp / fake["support"], 6) == fake["recall"]
    assert round(tn / real["support"], 6) == real["recall"]
    assert isclose(macro_f1(tp, tn, fp, fn), run["clean_test"]["macro_f1"])
    return tp, tn, fp, fn


def routing_scores(counts, k):
    """Exact uniform-routing expectation and best feasible M-F1 under perfect review."""
    tp, tn, fp, fn = counts
    total = comb(n, k)
    weighted_scores = []
    cases = 0
    ceiling = 0.0
    for corrected_fp in range(min(fp, k) + 1):
        for corrected_fn in range(min(fn, k - corrected_fp) + 1):
            reviewed_correct = k - corrected_fp - corrected_fn
            if reviewed_correct > tp + tn:
                continue
            ways = comb(fp, corrected_fp) * comb(fn, corrected_fn) * comb(tp + tn, reviewed_correct)
            score = macro_f1(
                tp + corrected_fn, tn + corrected_fp, fp - corrected_fp, fn - corrected_fn
            )
            cases += ways
            weighted_scores.append(score * (ways / total))
            ceiling = max(ceiling, score)
    assert cases == total
    return fsum(weighted_scores), ceiling


confusions = [recover_confusion_counts(run) for run in runs]
budget = range(49)
share_pct = 100 * np.arange(len(budget)) / n
scores = np.array([[routing_scores(counts, k) for k in budget] for counts in confusions])
uniform, ceiling = scores.mean(axis=0).T
base = uniform[0]
assert isclose(base, np.mean([run["clean_test"]["macro_f1"] for run in runs]))
assert isclose(base, ceiling[0])
assert np.all(uniform <= ceiling + 1e-12)
assert np.all(np.diff(uniform) >= -1e-12)
assert np.all(np.diff(ceiling) >= -1e-12)
example = 10
example_x = share_pct[example]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "mathtext.fontset": "stix",
    "axes.labelsize": 12,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(7.2, 4.6))
fig.subplots_adjust(left=0.107, right=0.85, bottom=0.147, top=0.89)
ink = "#203644"
accent = "#9e0142"
muted = "#4e606c"

ax.set_title("Illustrative routing on PolitiFact", fontweight="bold", pad=10, color=ink)
ax.set_xlabel("Titles sent to verification (%)", fontweight="bold", color=ink)
ax.set_ylabel("System M-F1", fontweight="bold", color=ink)
ax.set(xlim=(-1, 50), ylim=(0.900, 1.006), xticks=np.arange(0, 51, 10), yticks=np.arange(91, 101) / 100)
ax.grid(axis="y", color="#dbe1e5", alpha=0.75, lw=0.6)
ax.set_axisbelow(True)

ax.plot(share_pct, ceiling, color="#72888c", lw=1.5, zorder=2)
step = slice(None, None, 2)
points = ax.scatter(share_pct[step], ceiling[step], c=(ceiling - base)[step],
                    cmap="viridis", norm=Normalize(0, 1 - base), s=34,
                    edgecolor=ink, linewidth=0.48, label="Theoretical ceiling", zorder=3)
ax.plot(share_pct, uniform, color=muted, linestyle=(0, (5, 2.7)), lw=2,
        label="Uniform routing (expected)", zorder=2)
ax.axvline(example_x, color=accent, ls=":", lw=1.4, alpha=0.72)
ax.scatter([example_x], [ceiling[example]], s=150, marker="*", c=accent, ec="white", lw=0.9, zorder=5)
ax.scatter([example_x], [uniform[example]], s=30, marker="o", c="white", ec=accent, lw=1.2, zorder=4)

ax.annotate("10-title budget (10.1%)", xy=(example_x, 0.940), xytext=(13.4, 0.936),
            color=accent, fontsize=10.5, va="center",
            arrowprops={"arrowstyle": "-", "color": accent, "lw": 0.8})
ax.annotate(f"No routing\n{base:.4f}", (0, base),
            xytext=(3.2, 0.928), color=ink, fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.8})

ax.legend(loc="upper center", bbox_to_anchor=(0.414, 0.925),
          framealpha=0.96, facecolor="white", edgecolor="#d0d9dd", prop={"size": 9})
zoom = ax.inset_axes([0.60, 0.51, 0.35, 0.28])
zoom.plot(share_pct, ceiling, color="#72888c", lw=1.5)
zoom.scatter(share_pct, ceiling, c=ceiling - base, cmap="viridis",
             norm=points.norm, s=22, edgecolor=ink, linewidth=0.4, zorder=3)
zoom.axvline(example_x, color=accent, ls=":", lw=1.1, alpha=0.72)
zoom.scatter([example_x], [ceiling[example]], s=90, marker="*", c=accent, ec="white", lw=0.7, zorder=4)
zoom.set(xlim=(6, 12), ylim=(0.967, 1.005), xticks=[6, 8, 10, 12], yticks=[0.97, 0.99, 1.00])
zoom.tick_params(labelsize=7, length=2)
zoom.set_title("Ceiling near the marked budget", fontsize=8.5, pad=4)
mark_inset(ax, zoom, loc1=2, loc2=4, fc="none", ec="#a2abb1", ls="--", lw=0.7)

cbar = fig.colorbar(points, cax=fig.add_axes([0.875, 0.147, 0.022, 0.743]))
cbar.set_label("M-F1 gain at ceiling", rotation=270, labelpad=14, fontsize=10.5)
cbar.locator = MaxNLocator(nbins=5)
cbar.update_ticks()
cbar.ax.tick_params(labelsize=9)

output_root = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", root.parents[1] / "outputs"))
output_dir = output_root / "explain" / "routing_macro_f1"
output_dir.mkdir(parents=True, exist_ok=True)
out = output_dir / "fig9_routing_politifact.pdf"
fig.savefig(out, facecolor="white")
print(f"{out} | base={base:.6f} | k={example} ({example_x:.6f}%) | "
      f"uniform={uniform[example]:.6f} | ceiling={ceiling[example]:.6f}")

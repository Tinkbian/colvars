"""Plot two exploratory WTM-lambdaABF legs from stride-one Colvars trajectories.

python plot_estimate.py RESULTS --out plot.png
python plot_estimate.py ../evidence --bound boundFit --unbound unboundFit --out check.png

Assumes 2 fs, stepZeroData off, 50 uniform bins and Gromacs units. The total
force ft_l must already have the applied bias subtracted. The supplied 1 M
correction is specific to the fitted 300 K restraints in fit_candidate.
Requires NumPy and Matplotlib.
"""
import argparse
from array import array
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


BINS = 50
STEP_PS = 0.002
KJ_PER_KCAL = 4.184
BULK_KCAL = 10.387021765465185
COLORS = ("#146AA0", "#C45B19")
INK, MUTED = "#192F43", "#4B6373"


def read_leg(folder):
    """Read successive restart files and retain the first copy of each boundary."""
    manifest = folder / "run.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if float(meta["dt_fs"]) != 2 or int(meta["stride"]) != 1:
            raise ValueError(f"{folder}: require 2 fs and stride one")
    config = folder / "colvars.in"
    if config.exists():
        source = re.sub(r"(?m)#.*$", "", config.read_text(encoding="utf-8-sig"))
        if not re.search(r"(?im)^\s*units\s+gromacs\s*$", source):
            raise ValueError(f"{folder}: require Gromacs units")
        if re.search(r"(?im)^\s*stepZeroData\s+(on|yes|true|1)\b", source):
            raise ValueError(f"{folder}: step zero should be excluded")

    previous = sorted(folder.glob("through_*.traj"), key=lambda f: int(f.stem.split("_")[-1]))
    lam, forces = array("d"), array("d")
    for path in previous + [folder / "labf.colvars.traj"]:
        first, header = True, False
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "#":
                    header = fields[1:2] == ["step"] and fields[-3:] == ["l", "ft_l", "fa_l"]
                    continue
                if not header:
                    raise ValueError(f"{path}: expected step ... l ft_l fa_l")
                step = int(fields[0])
                value, total, applied = map(float, fields[-3:])
                if not (0 <= value <= 1 and math.isfinite(total) and math.isfinite(applied)):
                    raise ValueError(f"{path}: invalid sample at {step}")
                if first and lam and step == len(lam)-1:
                    if abs(lam[-1] - value) > 1e-10:
                        raise ValueError(f"{path}: lambda discontinuity at step {step}")
                    first = False
                    continue
                if step != len(lam):
                    raise ValueError(f"{path}: expected step {len(lam)}, found {step}")
                first = False
                lam.append(value)
                forces.append(total)
        if first:
            raise ValueError(f"{path}: empty trajectory")
    if len(lam) < 2:
        raise ValueError(f"{folder}: no samples after step zero")
    return np.frombuffer(lam, dtype=float), np.frombuffer(forces, dtype=float)


def summarize(folder, trajectory, checkpoints):
    lam, force = trajectory
    indices = np.minimum((lam[1:] * BINS).astype(int), BINS-1)
    # Colvars stores the generalized force. dA/dlambda is its negative.
    gradient_samples = -force[1:] / KJ_PER_KCAL
    counts, sums = np.zeros(BINS, dtype=int), np.zeros(BINS)
    coverage, estimates = [], []
    start = 0
    for stop in np.unique(np.append(checkpoints, len(indices))):
        ids = indices[start:stop]
        counts += np.bincount(ids, minlength=BINS)
        sums += np.bincount(ids, weights=gradient_samples[start:stop], minlength=BINS)
        # A(0)-A(1) is the negative integral over all bin widths.
        coverage.append(np.count_nonzero(counts))
        estimates.append(-np.mean(sums / counts) if counts.all() else np.nan)
        start = stop
    gradient = np.divide(sums, counts, out=np.full(BINS, np.nan), where=counts > 0)
    centers = (np.arange(BINS) + 0.5) / BINS
    for suffix, expected in (("count", counts), ("grad", gradient * KJ_PER_KCAL)):
        path = folder / f"labf.abf1.{suffix}"
        if path.exists():
            grid = np.loadtxt(path, ndmin=2)
            if grid.shape != (BINS, 2) or not np.allclose(grid[:, 0], centers, rtol=0, atol=1e-10):
                raise ValueError(f"{path}: expected {BINS} bins over [0, 1]")
            valid = np.isfinite(expected)
            if not np.allclose(grid[valid, 1], expected[valid], rtol=0, atol=1e-6):
                raise ValueError(f"{path}: ABF data disagree with the recorded trajectory")
    return counts, gradient, np.array(coverage[:len(checkpoints)]), np.array(estimates[:len(checkpoints)])


def plot(folders, out):
    trajectories = [read_leg(folder) for folder in folders]
    common = min(len(lam)-1 for lam, force in trajectories)
    checkpoints = np.unique(np.linspace(1, common, min(common, 1200), dtype=int))
    datasets = [summarize(folder, traj, checkpoints) for folder, traj in zip(folders, trajectories)]
    time = checkpoints * STEP_PS
    binding = datasets[1][3] - datasets[0][3] + BULK_KCAL
    centers = (np.arange(BINS)+0.5) / BINS
    count_both = np.stack([d[0] for d in datasets])
    occupied = np.flatnonzero(count_both.any(axis=0))
    limits = (max(0, (occupied[0]-1)/BINS), min(1, (occupied[-1]+2)/BINS))

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#B8C8D3",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13.3, 8.4))
    grid = fig.add_gridspec(2, 2)
    trace_grid = grid[0, 0].subgridspec(2, 1, hspace=.16)
    trace = fig.add_subplot(trace_grid[0])
    trace2 = fig.add_subplot(trace_grid[1], sharex=trace, sharey=trace)
    trace.tick_params(labelbottom=False)
    count = fig.add_subplot(grid[0, 1])
    gradient = fig.add_subplot(grid[1, 0])
    running = fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(left=.085, right=.972, bottom=.116, top=.818, hspace=.52, wspace=.25)
    fig.text(.055, .932, "Exploratory WTM–λABF binding estimate", fontsize=20, weight="bold")
    fig.text(.055, .892, f"{BINS} uniform λ bins   /   2 fs per step   /   300 K   /   1 M correction  +{BULK_KCAL:.3f} kcal/mol",
             color=MUTED, fontsize=11)
    legend = []
    for i, (label, color, trajectory, data) in enumerate(zip(("Bound", "Unbound"), COLORS, trajectories, datasets)):
        lam, _ = trajectory
        counts, grad, coverage, _ = data
        legend.append(Line2D([], [], color=color, lw=3, label=f"{label}   {np.count_nonzero(counts)}/{BINS} bins"))
        panel = (trace, trace2)[i]
        # Retain extrema at display resolution even for multi-million-step legs.
        start = np.arange(0, len(lam), max(1, math.ceil(len(lam)/900)))
        times = start * STEP_PS
        panel.fill_between(times, np.minimum.reduceat(lam, start), np.maximum.reduceat(lam, start),
                           color=color, alpha=.32, linewidth=0)
        means = np.add.reduceat(lam, start) / np.diff(np.append(start, len(lam)))
        panel.plot(times, means, color=color, lw=.85)
        panel.set_ylabel("λ")
        panel.yaxis.set_major_locator(MaxNLocator(nbins=3))
        count.bar(centers + (i-.5)*.42/BINS, counts, width=.4/BINS, color=color)
        gradient.plot(centers, grad, color=color, lw=1.5, marker="o", ms=4)
        if not np.isfinite(binding[-1]):
            running.step(time, coverage, where="post", color=color, lw=1.8)
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.974, .979), frameon=False, fontsize=11)
    trace2.set(xlabel="Time (ps)", xlim=(0, max(len(t[0])-1 for t in trajectories)*STEP_PS))
    count.set(xlabel="λ", ylabel="Samples per bin", xlim=limits)
    count.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    gradient.set(xlabel="λ", ylabel="dA/dλ (kcal/mol)", xlim=limits)
    running.set(xlabel="Time per leg (ps)", xlim=(0, time[-1]))
    if np.isfinite(binding[-1]):
        running.plot(time, binding, color="#63439B", lw=1.6)
        running.plot(time[-1], binding[-1], "o", ms=5, color="#63439B", clip_on=False)
        running.set_ylabel("ΔGbind (kcal/mol)")
        title = f"Running ΔGbind  ·  {binding[-1]:+.2f} kcal/mol"
        note = "ΔGbind = unbound − bound + 1 M correction. Each leg uses A(0) − A(1). The curve starts after both legs visit every bin."
    else:
        title = "Coverage over time"
        running.set_ylabel("Distinct λ bins visited")
        running.yaxis.set_major_locator(MaxNLocator(integer=True))
        running.set_ylim(bottom=0)
        note = "ΔGbind is unavailable until both legs visit all 50 bins. The gradient panel omits unsampled bins."
    for ax, label in zip((trace, trace2, count, gradient, running),
                         ("λ trajectory  ·  mean and range", "", "Sampling by λ", "Mean free-energy gradient", title)):
        ax.set_title(label, loc="left", fontsize=13, color=INK, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.7, color="#DFE7EC")
        ax.tick_params(length=3, pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    fig.text(.055, .026, note, fontsize=10.2, color=MUTED)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"{out}: {title} at {time[-1]:g} ps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bound", default="boundA")
    parser.add_argument("--unbound", default="unboundA")
    args = parser.parse_args()
    try:
        plot((args.folder / args.bound, args.folder / args.unbound), args.out)
    except (ValueError, OSError) as error:
        parser.error(str(error))

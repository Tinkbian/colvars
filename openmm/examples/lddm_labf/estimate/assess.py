"""Assess matched BFEE WTM-lambdaABF legs, with predefined time exclusions.

python assess.py DATA --runs A B --discard 40000 --out assessment.json
Requires the original per-step trajectories and matching ABF files. Does
not impute missing bins or use an adaptive bias as a physical gradient.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bulk_correction import bulk_correction, read_restraints
from integrate_lddm import read_grid, read_units

KJ = 4.184
LEGS = ("bound", "unbound")


def read_trajectory(folder):
    n = sum(read_grid(folder / "labf.abf1.count", int))
    a = np.empty((n, 3), dtype=np.float64)
    last = -1
    for path in [*sorted(folder.glob("through_*.traj")), folder / "labf.colvars.traj"]:
        header, first = False, True
        with path.open() as f:
            for line in f:
                if line.startswith("#"):
                    header = line.split()[-3:] == ["l", "ft_l", "fa_l"]
                    continue
                if not line.strip():
                    continue
                if not header:
                    raise ValueError(f"Wrong trajectory columns at {path}")
                fields = line.split()
                step = int(fields[0])
                if first and step == last and last > 0 and abs(float(fields[-3])-a[last-1,0]) < 1.e-9:
                    first = False
                    continue
                first = False
                if step != last+1 or step > n:
                    raise ValueError(f"Check stride, segment order, repeated steps and endpoint at {path}:{step}")
                if step > 0:
                    a[step-1] = fields[-3:]
                last = step
    if (last != n or n <= 0 or not np.all(np.isfinite(a)) or
            np.any(a[:,0] < 0) or np.any(a[:,0] > 1)):
        raise ValueError(f"Invalid or incomplete frames in {folder}")
    return a


def bins(a, size=50):
    x = np.minimum((size*a[:,0]).astype(int), size-1)
    return np.bincount(x, minlength=size), np.bincount(x, weights=-a[:,1], minlength=size)


def ti(n, total):
    if np.any(n == 0):
        return None
    return -float(np.mean(total/n)) / KJ


def estimate(a, size=50):
    n, total = bins(a, size)
    return dict(samples=len(a), occupied=int(np.count_nonzero(n)), min_count=int(n.min()),
                bins_over_1000=int(np.sum(n >= 1000)), kcal=ti(n,total))


def bind(b, u, c):
    return None if b is None or u is None else u-b+c


def passage(a):
    # Count complete high -> low -> high excursions, including the first
    # if this segment really starts in the high region.
    l = a[:,0]
    tagged = np.flatnonzero((l <= 0.05) | (l >= 0.95))
    side = l[tagged] >= .95
    switches = np.count_nonzero(side[1:] != side[:-1])
    cycles = max(0, int(switches)-(int(not side[0]) if len(side) else 0))//2
    return dict(low_to_high_or_back=int(switches), high_low_high=cycles)


def diagnostic(a):
    low = a[a[:,0] < .05]
    net = np.abs(a[:,1]+a[:,2])
    jumps = np.abs(np.diff(a[:,0]))
    return dict(**passage(a), low_count=len(low), low_abs_ft_percentiles_kJ=(
        np.percentile(abs(low[:,1]), [50,95,99,99.9,100]).tolist() if len(low) else None),
        max_abs_net_force_kJ=float(net.max()), largest_lambda_jump=float(jumps.max()),
        jumps_exceeding_point_one=int((jumps > .1).sum()),
        min_lambda=float(a[:,0].min()), max_lambda=float(a[:,0].max()))


def block_sensitivity(a, steps):
    """Delete contiguous blocks and recompute all 50 conditional means."""
    if len(a) % steps or len(a)//steps < 3:
        return None
    n, total = bins(a)
    omitted = []
    for i in range(0,len(a),steps):
        counts, subtotals = bins(a[i:i+steps])
        omitted.append(ti(n-counts, total-subtotals))
    if None in omitted:
        return None
    ref = float(np.mean(omitted))
    scale = (len(omitted)-1)/len(omitted)
    return dict(block_steps=steps, omitted_estimates=omitted,
                jackknife_kcal=math.sqrt(scale*sum((x-ref)**2 for x in omitted)))


def audit(folder, leg):
    meta = json.loads((folder/"run.json").read_text())
    if meta["leg"] != leg or int(meta["stride"]) != 1 or meta["smoke"] != "False":
        raise ValueError(f"Unexpected leg, stride, or diagnostic input in {folder}")
    config = folder/"colvars.in"
    text = config.read_text()
    expected = 6 if leg == "bound" else 0
    if len(re.findall(r"(?im)^\s*lambdaColvar\s+l\s*$", text)) != expected:
        raise ValueError(f"Incorrect number of scaled restraints in {folder}")
    if "subtractAppliedForce" not in text:
        raise ValueError(f"Check applied force convention in {folder}")
    read_units(folder/"labf.abf1.grad", "gromacs")
    a = read_trajectory(folder)
    n, total = bins(a)
    if not np.array_equal(n, read_grid(folder/"labf.abf1.count",int)):
        raise ValueError(f"ABF counts disagree with recorded lambda values in {folder}")
    grad = np.array(read_grid(folder/"labf.abf1.grad",float))
    used = n > 0
    residual = float(np.max(np.abs(grad[used] - total[used]/n[used])))
    if residual > 1.e-6:
        raise ValueError(f"ABF gradient does not match -ft_l in {folder}")
    return a, meta, residual


def interval(arrays, start, stop, correction, size=50):
    r = {k:estimate(a[start:stop],size) for k,a in arrays.items()}
    return dict(start_exclusive=start, end_inclusive=stop, **r,
                bind_kcal=bind(r["bound"]["kcal"],r["unbound"]["kcal"],correction))


def summarize(runs, correction, key):
    result = {}
    for leg in LEGS:
        values = [r[key][leg]["kcal"] for r in runs]
        if None in values:
            return dict(bind_kcal=None, sem_kcal=None)
        result[leg] = float(np.mean(values))
        result[leg+"_sem"] = (float(np.std(values, ddof=1)) / math.sqrt(len(values))
                              if len(values) > 1 else None)
    return dict(**result, bind_kcal=bind(result["bound"], result["unbound"], correction),
                sem_kcal=(math.hypot(result["bound_sem"],result["unbound_sem"]) if len(runs)>1 else None))


def assess(data, tags, discard, out):
    results, rows = [], []
    seen = set()
    parameters = None
    hashes = {}
    for tag in tags:
        cfg = data/("bound"+tag)/"colvars.in"
        _, centers, constants = read_restraints(cfg, "gromacs")
        if parameters and parameters != (centers, constants):
            raise ValueError("Do not combine different bound Hamiltonians")
        parameters = centers, constants
        correction = bulk_correction(centers, constants, 300.)
        arrays, diagnostics = {}, {}
        for leg in LEGS:
            a, meta, err = audit(data/(leg+tag), leg)
            if (leg, meta["seed"]) in seen:
                raise ValueError("Repeated seed")
            seen.add((leg,meta["seed"]))
            if hashes.setdefault(leg,meta["input_sha256"]) != meta["input_sha256"]:
                raise ValueError(f"Input hash changed for {leg}")
            if len(a) <= discard+2 or float(meta["dt_fs"]) != 2.0:
                raise ValueError("Need matched 2 fs trajectories and more steps")
            arrays[leg] = a
            diagnostics[leg] = dict(seed=int(meta["seed"]), gradient_error_kJ=err,
                all_steps=diagnostic(a), retained=diagnostic(a[discard:]),
                block_sensitivity=[s for m in (10000,20000,40000,80000)
                                   if (s:=block_sensitivity(a[discard:],m))])
        end = len(arrays["bound"])
        if end != len(arrays["unbound"]):
            raise ValueError("Both legs must have the same length")
        def window(start, stop, size=50):
            return interval(arrays,start,stop,correction,size)
        mid = (end+discard)//2
        result = dict(run=tag, diagnostics=diagnostics, full=window(0,end),
            retained=window(discard,end), first_retained_half=window(discard,mid),
            second_retained_half=window(mid,end),
            by_grid={str(m):window(discard,end,m) for m in (25,50,100,200)},
            by_discard={str(i):window(i,end) for i in range(0,end//2+1,20000)},
            cumulative=[window(0,j) for j in range(10000,end+1,10000)])
        results.append(result)
        profiles = {k:bins(v[discard:]) for k,v in arrays.items()}
        for i in range(50):
            row = [tag,(i+.5)/50]
            for k in LEGS:
                n,t = profiles[k]
                row.extend([int(n[i]),t[i]/n[i]/KJ if n[i] else None])
            row.append((row[3]-row[5])/50 if row[3] is not None and row[5] is not None else None)
            rows.append(row)
    info = dict(units="kcal/mol", temperature_K=300., dt_fs=2., discard_steps=discard,
                bulk_kcal=correction, runs=results,
                full=summarize(results,correction,"full"),
                retained=summarize(results,correction,"retained"),
                caveat="Exploratory TI. Shared NPT starts. No convergence implied by coverage or SEM.")
    out.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    with out.with_suffix(".csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run","lambda","n_bound","dA_bound_kcal","n_unbound","dA_unbound_kcal",
                         "bind_bin_without_bulk_kcal"])
        writer.writerows(rows)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--runs", nargs="+",default=["A"])
    cli.add_argument("--discard",type=int,default=40000)
    cli.add_argument("--out",type=Path,default=Path("assessment.json"))
    args = cli.parse_args()
    if args.discard < 0:
        cli.error("discard must be nonnegative")
    info = assess(args.data,args.runs,args.discard,args.out)
    for name in ("full","retained"):
        print(name,info[name])
    if info["retained"]["bind_kcal"] is None:
        raise SystemExit(2)

"""Rebuild Colvars ABF bins from every pre-integration lambda and ft_l."""
import argparse
import json
import math
from pathlib import Path

from integrate_lddm import read_grid, read_units


def check(directory):
    directory = Path(directory)
    grad_path = directory / "labf.abf1.grad"
    read_units(grad_path, "gromacs")
    gradients = read_grid(grad_path, float)
    counts = read_grid(grad_path.with_suffix(".count"), int)
    if len(counts) != len(gradients):
        raise ValueError("Inconsistent grids")
    n = len(counts)
    rebuilt = [0]*n
    sums = [0.]*n
    lmin, lmax, max_bias, max_force = 1., 0., 0., 0.
    low = []
    last_step = -1
    restart = []
    backups = sorted(directory.glob("through_*.traj"))
    if not backups and (directory/"labf.colvars.traj.BAK").exists():
        backups = [directory/"labf.colvars.traj.BAK"]
    for path in backups+[directory/"labf.colvars.traj"]:
        with path.open() as handle:
            header = False
            for line in handle:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "#":
                    if fields[-3:] != ["l", "ft_l", "fa_l"]:
                        raise ValueError(f"Wrong trajectory columns in {path}")
                    header = True
                    continue
                if not header:
                    raise ValueError(f"Missing header in {path}")
                step = int(fields[0])
                lam, ft, bias = map(float, fields[-3:])
                if not (0 <= lam <= 1 and math.isfinite(ft) and math.isfinite(bias)):
                    raise ValueError(f"Invalid data at {path} step {step}")
                if step == last_step:
                    if abs(previous[0]-lam) > 1.e-10:
                        raise ValueError(f"Lambda jump on restart at {step}")
                    restart.append(dict(step=step, lambda_error=abs(previous[0]-lam),
                                        force_error_kJ=abs(previous[1]-ft)))
                    continue
                if step != last_step+1:
                    raise ValueError(f"Expected stride 1 and all segments at step {last_step+1}")
                last_step, previous = step, (lam, ft)
                # stepZeroData is off. ABF collected the first copy of a checkpoint step.
                if step == 0:
                    initial = lam
                    continue
                idx = min(int(lam*n), n-1)
                rebuilt[idx] += 1
                sums[idx] -= ft
                lmin, lmax = min(lmin, lam), max(lmax, lam)
                max_bias, max_force = max(max_bias, abs(bias)), max(max_force, abs(ft))
                if lam < .05:
                    low.append(abs(ft))
    if counts != rebuilt or last_step <= 0:
        raise ValueError("ABF sample counts disagree with the recorded lambda sequence")
    err = max(abs(total/count-g) for total, count, g in zip(sums, counts, gradients) if count)
    return dict(path=directory.name, samples=last_step, occupied_bins=sum(c > 0 for c in counts),
                bins=n, min_count=min(counts), initial_lambda=initial, lambda_range=[lmin, lmax],
                low_lambda_samples=len(low), low_lambda_max_abs_ft_kJ=max(low, default=None),
                max_abs_ft_kJ=max_force, max_abs_applied_force_kJ=max_bias,
                max_gradient_error_kJ=err, restarts=restart, counts_match=True, passed=err < 1.e-6)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", nargs="+", type=Path)
    results = [check(d) for d in cli.parse_args().directory]
    print(json.dumps(results, indent=2, allow_nan=False))
    if not all(r["passed"] for r in results):
        raise SystemExit(1)

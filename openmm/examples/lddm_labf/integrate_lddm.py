"""Integrate uniform Colvars lambda-ABF grids and combine the two LDDM legs.

Example: python integrate_lddm.py --bound bound/labf --unbound water/labf --bulk-kcal VALUE

PREFIX is the output prefix of PREFIX.abf1.grad, PREFIX.abf1.count and
PREFIX.colvars.state. Specify an explicit .grad path for other ABF names.
Each repeat of a leg must be a statistically independent simulation of that leg.
The two legs must use the same temperature and lambda=1 as the coupled state.
Only combine legs when the six bound restraints are scaled by 1-lambda and
their derivative is included in the sampled gradient. Use the BFEE standard
state work of applying those exact restraints in bulk, in kcal/mol.
"""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev


KCAL_DIVISOR = {"real": 1.0, "gromacs": 4.184}


def read_grid(path, value_type):
    """Require a single one-dimensional midpoint grid covering [0,1]."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    if len(lines) < 3 or lines[0].split() != ["#", "1"] or not lines[1].startswith("#"):
        raise ValueError(f"{path}: expected one 1-D Colvars grid")
    lower, width, size, periodic = lines[1][1:].split()
    size = int(size)
    if (size < 1 or periodic != "0" or float(lower) != 0.0
            or not math.isclose(float(width)*size, 1.0, abs_tol=1e-10)
            or len(lines) != size + 2):
        raise ValueError(f"{path}: expected a complete, nonperiodic grid from 0 to 1")
    values = []
    for i, line in enumerate(lines[2:]):
        center, raw = line.split()
        if not math.isclose(float(center), (i + 0.5)/size, abs_tol=1e-10):
            raise ValueError(f"{path}: unexpected lambda center in bin {i}")
        value = value_type(raw)
        if not math.isfinite(value) or (value_type is int and value < 0):
            raise ValueError(f"{path}: invalid value in bin {i}")
        values.append(value)
    return values


def gradient_path(prefix):
    if prefix.suffix == ".grad":
        return prefix
    standard = Path(str(prefix) + ".abf1.grad")
    plain = Path(str(prefix) + ".grad")
    return plain if not standard.is_file() and plain.is_file() else standard


def read_units(grad_path, requested):
    prefix = grad_path.with_suffix("")
    state = Path(str(prefix) + ".colvars.state")
    if not state.is_file() and prefix.suffix:
        state = Path(str(prefix.with_suffix("")) + ".colvars.state")
    if state.is_file():
        with state.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip() == "}":
                    break
                match = re.fullmatch(r"\s*units\s+(\S+)\s*", line)
                if match:
                    units = match.group(1)
                    if units not in KCAL_DIVISOR or requested not in ("auto", units):
                        raise ValueError(f"{state}: unexpected units {units!r} for --units {requested}")
                    return units
    if requested == "auto":
        raise ValueError(f"{state}: missing units, specify --units real or --units gromacs")
    return requested


def integrate_leg(prefix, units="auto", min_count=1):
    path = gradient_path(Path(prefix))
    units = read_units(path, units)
    gradients = read_grid(path, float)
    counts = read_grid(path.with_suffix(".count"), int)
    if len(gradients) != len(counts):
        raise ValueError(f"{path}: count and gradient grids differ")
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    n = len(counts)
    missing = [i for i, count in enumerate(counts) if count < min_count]
    # g_i is the bin-averaged dA/dlambda. Every bin contributes its full
    # width, including the first and last half-bins outside the center grid.
    delta = None if missing else -math.fsum(gradients) / n / KCAL_DIVISOR[units]
    return {
        "gradient_file": str(path), "units": units, "bins": n, "samples": sum(counts),
        "min_bin_count": min(counts), "max_bin_count": max(counts),
        "under_sampled_bin_centers": [(i + 0.5)/n for i in missing],
        "A0_minus_A1_kcal": delta,
    }


def summarize_leg(paths, units, min_count):
    runs = [integrate_leg(path, units, min_count) for path in paths]
    estimates = [run["A0_minus_A1_kcal"] for run in runs]
    complete = None not in estimates
    return {
        "runs": runs,
        "A0_minus_A1_kcal": mean(estimates) if complete else None,
        "sem_kcal": stdev(estimates)/math.sqrt(len(runs)) if complete and len(runs) > 1 else None,
    }


def combine(bound, unbound, bulk_kcal):
    """BFEE LDDM step 1 = -B, step 3 = U + C, with both B and U from 1 to 0."""
    result = {"deltaG_bind_kcal": None, "sem_kcal": None}
    if bound is None or unbound is None or bulk_kcal is None:
        return result
    b, u = bound["A0_minus_A1_kcal"], unbound["A0_minus_A1_kcal"]
    if b is not None and u is not None:
        result["deltaG_bind_kcal"] = u - b + bulk_kcal
        if bound["sem_kcal"] is not None and unbound["sem_kcal"] is not None:
            result["sem_kcal"] = math.hypot(bound["sem_kcal"], unbound["sem_kcal"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for leg in ("bound", "unbound"):
        parser.add_argument("--"+leg, type=Path, action="append", default=[], metavar="PREFIX",
                            help=f"{leg} Colvars prefix or .grad path, repeat for independent runs")
    parser.add_argument("--units", choices=["auto", *KCAL_DIVISOR], default="auto",
                        help="default reads each state separately, explicit units must agree with the state")
    parser.add_argument("--min-count", type=int, default=1, help="required samples per bin in each run")
    bulk = parser.add_mutually_exclusive_group()
    bulk.add_argument("--bulk-kcal", type=float, help="signed BFEE bulk restraint work in kcal/mol")
    bulk.add_argument("--bulk-from", type=Path, help="compute 1 M term at 300 K from the bound runner's colvars.in")
    args = parser.parse_args()
    paths = args.bound + args.unbound
    if not paths:
        parser.error("supply at least one --bound or --unbound prefix")
    if len({gradient_path(p).resolve() for p in paths}) != len(paths):
        parser.error("each gradient file must be unique")
    try:
        if args.bulk_from:
            from bulk_correction import read_restraints, bulk_correction
            _, centers, constants = read_restraints(args.bulk_from, "gromacs")
            for path in args.bound:
                config = path.parent/"colvars.in"
                if read_restraints(config, "gromacs")[1:] != (centers, constants):
                    raise ValueError(f"Restraints in {config} differ from the bulk correction")
                if len(re.findall(r"(?im)^\s*lambdaColvar\s+l\s*$", config.read_text())) != 6:
                    raise ValueError(f"Expected six lambda-coupled terms in {config}")
            args.bulk_kcal = bulk_correction(centers, constants, 300.)
        if args.bulk_kcal is not None and (not math.isfinite(args.bulk_kcal) or not args.bound or not args.unbound):
            parser.error("A bulk correction requires a finite value and both legs")
        legs = {name: summarize_leg(paths, args.units, args.min_count)
                for name, paths in (("bound", args.bound), ("unbound", args.unbound)) if paths}
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    result = combine(legs.get("bound"), legs.get("unbound"), args.bulk_kcal)
    all_covered = all(leg["A0_minus_A1_kcal"] is not None for leg in legs.values())
    print(json.dumps({"legs": legs, "bulk_kcal": args.bulk_kcal, "min_count": args.min_count,
                      "coverage_complete": all_covered, **result}, indent=2, allow_nan=False))
    return 0 if all_covered else 2


if __name__ == "__main__":
    raise SystemExit(main())

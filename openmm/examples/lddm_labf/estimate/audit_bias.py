"""Replay one-dimensional gridded ABF + well-tempered metadynamics from lddm_labf.

Run with Python 3 and stride-one trajectories, e.g. python audit_bias.py boundA unboundA.
This checks the force bookkeeping, not equilibrium or convergence of the physical PMF.
"""
import argparse
import json
import math
from pathlib import Path
import re


KB = 0.001987191 * 4.184  # kJ/(mol K), colvarproxy_openmm.cpp
TOL = 1e-6               # kJ/mol per unit lambda
DEFAULTS = dict(width=0.02, full=40, minimum=0, weight=0.4, frequency=100,
                hill_width=3.0, bias_temperature=4000.0)


def parameters(directory):
    path = directory / "colvars.in"
    if not path.exists():
        return dict(DEFAULTS, source="fallback 40/0, 0.4 kJ/mol every 100 steps")
    text = re.sub(r"(?m)#.*$", "", path.read_text(encoding="utf-8-sig"))

    def block(name):
        # The template has exactly one l CV, ABF and metadynamics block.
        matches = re.findall(r"(?i)\b" + name + r"\s*\{((?:[^{}]|\{[^{}]*\})*)\}", text)
        if len(matches) != 1:
            raise ValueError(f"{path}: expected a single {name} block")
        return matches[0]

    def option(body, key, default=None):
        match = re.search(r"(?i)\b" + key + r"\s+([^\s{}]+)", body)
        if match:
            return match[1].lower()
        if default is None:
            raise ValueError(f"{path}: missing {key}")
        return default

    cv = block(r"colvar\s*(?=\{\s*name\s+l\b)")
    abf, meta = block("abf"), block("metadynamics")
    full = int(option(abf, "fullSamples", 200))
    freq = int(option(meta, "newHillFrequency", 1000))
    if (option(text, "units") != "gromacs" or int(option(text, "colvarsTrajFrequency")) != 1
            or float(option(cv, "lowerBoundary")) != 0 or float(option(cv, "upperBoundary")) != 1
            or option(abf, "colvars") != "l" or option(meta, "colvars") != "l"
            or int(option(meta, "gridsUpdateFrequency", freq)) != freq
            or option(meta, "wellTempered") not in ("on", "yes", "true", "1")
            or re.search(r"(?i)\b(?:maxForce|inputPrefix|grid|gaussianSigmas|projectedABF)\b", abf+meta)
            or re.search(r"(?i)\bstepZeroData\s+(?:on|yes|true|1)\b", abf+meta)
            or re.search(r"(?i)\b(?:useGrids|applyBias|updateBias)\s+(?:off|no|false|0)\b", abf+meta)):
        raise ValueError(f"{path}: expected the lddm_labf gridded WTM-ABF template and stride 1")
    return dict(source=path.name, width=float(option(cv, "width")), full=full,
                minimum=int(option(abf, "minSamples", full//2)), frequency=freq,
                weight=float(option(meta, "hillWeight")), hill_width=float(option(meta, "hillWidth")),
                bias_temperature=float(option(meta, "biasTemperature")))


def trajectory(directory):
    segments = sorted(directory.glob("through_*.traj"))
    backup = directory / "labf.colvars.traj.BAK"
    if not segments and backup.exists():
        segments.append(backup)
    for path in segments + [directory / "labf.colvars.traj"]:
        with path.open(encoding="utf-8-sig") as stream:
            header = False
            first = True
            for line in stream:
                row = line.split()
                if not row:
                    continue
                if row[0] == "#":
                    header = row[-3:] == ["l", "ft_l", "fa_l"]
                    continue
                if not header:
                    raise ValueError(f"{path}: expected final trajectory columns l ft_l fa_l")
                # Orientation quaternions occupy several whitespace-separated fields.
                yield int(row[0]), *map(float, row[-3:]), first
                first = False


def grid(path, size, cast):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if len(rows) != size or any(len(row) != 2 or not math.isclose(float(row[0]), (i+0.5)/size)
                                for i, row in enumerate(rows)):
        raise ValueError(f"{path}: expected {size} midpoint bins on [0,1]")
    values = [cast(row[1]) for row in rows]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path}: nonfinite grid values")
    return values


def audit(directory):
    directory = Path(directory)
    p = parameters(directory)
    width, full, minimum = p["width"], p["full"], p["minimum"]
    size = round(1/width)
    if (not math.isclose(size*width, 1) or not 0 <= minimum < full
            or min(p["frequency"], p["weight"], p["hill_width"], p["bias_temperature"]) <= 0):
        raise ValueError("Invalid grid, sample ramp or WTM parameters")
    sigma2 = (width*p["hill_width"]/2)**2
    count, gradients = [0]*size, [0.]*size
    energy, hill_force = [0.]*size, [0.]*size
    last, hills, low_samples, crossings = -1, 0, 0, 0
    previous, edge = None, None
    low, high = 1., 0.
    max_jump, low_max, squared = 0., 0., 0.
    repeated, maxima, worst = [], {}, {}
    for step, lam, ft, fa, first in trajectory(directory):
        if not (0 <= lam <= 1 and math.isfinite(ft) and math.isfinite(fa)):
            raise ValueError(f"Invalid lambda or force at step {step}")
        if first and step == last and previous is not None:
            if abs(previous-lam) > 1e-10:
                raise ValueError(f"Restart lambda mismatch at {step}")
            repeated.append(step)
            continue  # The previous segment already sampled this checkpoint.
        if step != last+1:
            raise ValueError(f"Expected step {last+1}, got {step}. Supply all stride-one segments.")
        last = step
        if previous is not None:
            max_jump = max(max_jump, abs(lam-previous))
        previous = lam
        new_edge = 0 if lam < width else 1 if lam >= 1-width else None
        if new_edge is not None:
            crossings += int(edge is not None and edge != new_edge)
            edge = new_edge
        if not step:
            continue  # stepZeroData off, including a possible lambda=1 start.
        i = math.floor(lam/width)
        if not 0 <= i < size:
            raise ValueError(f"Off-grid lambda at step {step}, cannot replay the edge hills")
        low, high = min(low, lam), max(high, lam)
        if i == 0:
            low_samples += 1
            low_max = max(low_max, abs(ft))

        # Current-step forces enter the gradient sum before the ABF force is read.
        count[i] += 1
        gradients[i] -= ft
        ramp = min(1., max(0., (count[i]-minimum)/(full-minimum)))
        abf = ramp * gradients[i]/count[i]
        if step % p["frequency"] == 0:
            hills += 1
            height = p["weight"] * math.exp(-energy[i]/(KB*p["bias_temperature"]))
            # A hill is centered at the actual lambda but projected onto bin centers.
            for j in range(size):
                dx = (j+0.5)*width-lam
                q = dx*dx/sigma2
                if q <= 23:  # colvarbias_meta::calc_hills truncation
                    value = height*math.exp(-0.5*q)
                    energy[j] += value
                    hill_force[j] += value*dx/sigma2
        error = abs(fa-(abf+hill_force[i]))
        squared += error*error
        if not worst or error > worst["abs_error"]:
            worst = dict(step=step, lambda_value=lam, abs_error=error, ft_l=ft, fa_l=fa,
                         abf=abf, wtm=hill_force[i], reconstructed=abf+hill_force[i])
        for name, val in (("physical_ft_l", ft), ("applied_fa_l", fa), ("net", ft+fa),
                          ("abf", abf), ("wtm", hill_force[i])):
            maxima[name] = max(maxima.get(name, 0.), abs(val))
    if last <= 0:
        raise ValueError("No post-initialization samples")
    result = dict(path=str(directory), parameters=p, samples=last, hills=hills,
                  skipped_restart_steps=repeated, lambda_range=[low, high], max_abs_delta_lambda=max_jump,
                  edge_to_edge_passages=crossings, round_trips=crossings//2,
                  occupied_bins=sum(n > 0 for n in count), min_bin_count=min(count),
                  first_bin_samples=low_samples, first_bin_max_abs_ft_kJ=low_max if low_samples else None,
                  max_abs_force_kJ=maxima, worst_applied_force_kJ=worst,
                  rms_applied_error_kJ=math.sqrt(squared/last), tolerance_kJ=TOL,
                  passed=worst["abs_error"] <= TOL)
    count_file, grad_file = directory/"labf.abf1.count", directory/"labf.abf1.grad"
    if count_file.exists() or grad_file.exists():
        measured = grid(grad_file, size, float)
        error = max(abs(g-(s/n if n else 0.)) for g, s, n in zip(measured, gradients, count))
        match = count == grid(count_file, size, int)
        result.update(counts_match=match, max_gradient_error_kJ=error,
                      passed=result["passed"] and match and error <= TOL)
    else:
        result.update(counts_match=None, max_gradient_error_kJ=None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    results = []
    for directory in parser.parse_args().directories:
        try:
            results.append(audit(directory))
        except (OSError, ValueError, ArithmeticError) as exc:
            results.append(dict(path=str(directory), passed=False, error=str(exc)))
    print(json.dumps(results, indent=2, allow_nan=False))
    if not all(r["passed"] for r in results):
        raise SystemExit(1)

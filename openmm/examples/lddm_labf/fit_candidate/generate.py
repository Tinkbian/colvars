"""Refit a candidate from the archived OpenMM histograms with BFEE2 3.2.1.

Run with conda run -n bfee python -B generate.py [path/to/inner/package].
Only the archived data files are read. BFEE generates its windows in a
temporary directory. The candidate files in this script's directory are replaced.
"""
import argparse
import hashlib
import json
import math
from importlib.metadata import distribution
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bulk_correction import CVS, KB_KCAL, bulk_correction, read_restraints
from prepare_bfee import _check_endpoint, _convert


PACKAGE = "LDDM_lABF_package_20261212"
TEMPERATURE = 300.0
WINDOWS = 120


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_histograms(source, target):
    """BFEE's fitting script expects distances in angstrom and angles in degrees."""
    target.mkdir(parents=True)
    if not re.search(r"(?m)^\s*units\s+gromacs\s*$", (source / "eq.colvars.state").read_text()):
        raise ValueError("Expected the OpenMM Colvars state in gromacs units")
    details = {}
    for i, name in enumerate(("RMSD", *CVS), 1):
        path = source / f"eq.histogram{i}.dat"
        data = np.loadtxt(path)
        if not np.isfinite(data).all() or np.any(data[:, 1] < 0):
            raise ValueError(f"Invalid histogram {path}")
        if i in (1, 7):
            data[:, 0] *= 10
        np.savetxt(target / path.name, data, fmt="%.14g")
        if i == 1:
            continue
        x, counts = data.T
        h = int(np.argmax(counts))
        if h < 2 or h+2 >= len(x) or np.min(counts[[h-2, h, h+2]]) <= 0:
            raise ValueError(f"Cannot fit three populated points around {name}")
        dx = x[h+2] - x[h]
        if not math.isclose(dx, x[h]-x[h-2]) or not math.isclose(dx, 0.2 if name == "r" else 2):
            raise ValueError(f"Unexpected grid for {name}")
        left, peak, right = counts[[h-2, h, h+2]]
        k = math.log(peak**2 / (left*right)) / (2*KB_KCAL*TEMPERATURE*dx**2)
        if k <= 0 or not math.isfinite(k):
            raise ValueError(f"Nonpositive curvature for {name}")
        details[name] = {"histogram": path.name, "sha256": digest(path), "total_counts": int(counts.sum()),
                         "mode_deg_or_A": float(x[h]), "fit_counts": [int(left), int(peak), int(right)],
                         "fit_spacing_deg_or_A": float(dx), "independent_k": k}
    return details


def generate(package, temp):
    bfee = distribution("bfee2")
    if bfee.version != "3.2.1":
        raise ValueError("Use BFEE2 3.2.1 to reproduce this candidate")
    templates = Path(bfee.locate_file("BFEE2/templates_namd"))
    scripts = package / "02_code/scripts/bfee_amber"
    eq, bound = temp / "000_eq", temp / "001_MoleculeBound"
    source = scripts / bound.name
    order = re.findall(r"(?i)histogram\s*\{\s*colvars\s+(\w+)", (scripts / eq.name / "colvars_gmx.in").read_text())
    if order != ["RMSD", *CVS]:
        raise ValueError("Unexpected CV order in the archived 000_eq input")
    archived = package / "03_results/bfee_000_eq"
    details = stage_histograms(archived, eq / "output")
    last_step = int(re.search(r"(?m)^\s*step\s+(\d+)", (archived / "eq.colvars.state").read_text())[1])
    with (archived / "eq.colvars.traj").open() as trajectory:
        zero_rows = sum(1 for line in trajectory if line.split()[:1] == ["0"])
    bound.mkdir()
    shutil.copyfile(source / "colvars.in", bound / "colvars.in")
    (temp / "fep.tcl").touch()  # BFEE's updateCenters uses this marker for the alchemical route.
    updater = templates / "updateCenters.py"
    subprocess.run([sys.executable, "-B", updater], cwd=eq, check=True, capture_output=True)
    template_file = templates / "scriptTemplate.py"
    fit_script = runpy.run_path(str(template_file))["genarateLDDMFilesTemplate"]
    script = bound / "000_updateForceConstant.py"
    script.write_text(fit_script.substitute(temperature=TEMPERATURE, windows=WINDOWS), encoding="utf-8")
    subprocess.run([sys.executable, "-B", script], cwd=bound, check=True)
    full = bound / "colvars_files" / f"colvars_{WINDOWS}.in"
    _check_endpoint(temp, full)
    gmx = bound / "colvars_labf_gmx.in"
    gmx.write_text(_convert(full, source / gmx.name), encoding="utf-8")
    _, centers, constants = read_restraints(full, "real")
    _, c2, k2 = read_restraints(gmx, "gromacs")
    for name in CVS:
        if not (math.isclose(centers[name], details[name]["mode_deg_or_A"], abs_tol=1e-12)
                and math.isclose(constants[name], details[name]["independent_k"], rel_tol=1e-8)
                and math.isclose(c2[name], centers[name], rel_tol=1e-12)
                and math.isclose(k2[name], constants[name], rel_tol=1e-12)):
            raise ValueError(f"Fit or unit round-trip failed for {name}")
    report = {
        "status": "New candidate derived from the archived OpenMM 000_eq histograms. No original LDDM production windows or trajectories are implied.",
        "method": "BFEE2 3.2.1 updateCenters histogram mode followed by genarateLDDMFilesTemplate. Three points at mode and +/-2 bins. The quadratic coefficient of -ln(count)/(kB*T) is used directly as k.",
        "temperature_K": TEMPERATURE, "endpoint_index": WINDOWS,
        "archived_equilibration": {
            "state_step": last_step, "trajectory_rows_at_step_zero": zero_rows,
            "interpretation": "The complete supplied histograms were used. Their counts exceed the state step. Repeated step-zero evaluations are visible in the trajectory. The fit is a workflow test, with no convergence claim.",
        },
        "units": "Archived r histogram in nm converted to angstrom before fitting. Angles in degrees. k in kcal/mol per degree squared or per angstrom squared. Gromacs output in kJ/mol and nm.",
        "inputs": {path.name: digest(path) for path in (source / "colvars.in", source / gmx.name, updater, template_file)},
        "histograms": details, "centers": centers, "force_constants": constants,
        "unit_roundtrip_verified": True,
        "bulk_kcal_at_1M": bulk_correction(centers, constants, TEMPERATURE),
        "output_sha256": {file.name: digest(file) for file in (full, gmx)},
    }
    for path in (full, gmx):
        shutil.copyfile(path, HERE / path.name)
    (HERE / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(centers, constants, report["bulk_kcal_at_1M"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=HERE.parents[1] / PACKAGE / PACKAGE)
    with tempfile.TemporaryDirectory() as staging:
        generate(parser.parse_args().package.resolve(), Path(staging))

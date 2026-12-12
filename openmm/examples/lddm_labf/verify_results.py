"""Offline verification of the packaged trajectories and BFEE export."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from bulk_correction import bulk_correction, read_restraints
from check_sampling import check
from integrate_lddm import integrate_leg
from prepare_bfee import INPUTS, prepare_bfee


HERE = Path(__file__).resolve().parent
EV = HERE / "evidence"
FIT = HERE / "fit_candidate"


def check_export():
    # Reconstruct only the BFEE directory layout for the newly fitted endpoint.
    # No historical production window is assumed to exist.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        bfee = root / "BFEE"
        leg = bfee / "001_MoleculeBound"
        windows = leg / "colvars_files"
        windows.mkdir(parents=True)
        for name in INPUTS:
            shutil.copyfile(EV/"inputs"/name, bfee/name)
        (leg/"000_updateForceConstant.py").write_text("WINDOWS = 120\n")
        full = windows/"colvars_120.in"
        shutil.copyfile(FIT/full.name, full)
        out = prepare_bfee(bfee, root/"export", full_strength=full,
                           template=EV/"inputs"/"colvars_labf_gmx.in", engine="openmm")
        assert (out/"colvars_labf_gmx.in").read_text() == (FIT/"colvars_labf_gmx.in").read_text()
        for name in ("equilibrate.py", "run_lddm.py", "check_sampling.py", "integrate_lddm.py"):
            assert (out/name).read_bytes() == (HERE/name).read_bytes()
    print("BFEE export matches the fitted candidate and includes the runner scripts")


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    for line in (EV/"inputs.sha256").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((EV/path).read_bytes()).hexdigest() == digest, path
    print("Input hashes match")
    check_export()
    for folder in ("frame2", "fitframe"):
        for leg in ("bound", "unbound"):
            obj = json.loads((EV/folder/(leg+".json")).read_text())
            assert obj["passed"]
            err = max(abs(row["error_kJ"]) for row in obj["derivative_checks"])
            assert err < .01
            print(folder, leg, "max absolute derivative error (kJ/mol)", err)
    for row in json.loads((EV/"sampling.json").read_text()):
        current = check(EV/row["path"])
        assert current["passed"] and current["samples"] == row["samples"]
        assert current["occupied_bins"] == row["occupied_bins"]
        assert abs(current["max_gradient_error_kJ"]-row["max_gradient_error_kJ"]) < 1.e-8
        print(row["path"], current["samples"], "samples,", current["occupied_bins"], "occupied bins")
    results = json.loads((EV/"fit_integration.json").read_text())
    _, centers, constants = read_restraints(EV/"boundFit"/"colvars.in")
    assert math.isclose(bulk_correction(centers, constants, 300.), results["bulk_kcal"], abs_tol=1.e-10)
    for leg in ("bound", "unbound"):
        info = integrate_leg(EV/(leg+"Fit")/"labf", min_count=results["min_count"])
        assert info["A0_minus_A1_kcal"] is None
        assert info["under_sampled_bin_centers"] == results["legs"][leg]["runs"][0]["under_sampled_bin_centers"]
    assert not results["coverage_complete"] and results["deltaG_bind_kcal"] is None
    print("Correctly withheld binding free energy for incomplete coverage")


if __name__ == "__main__":
    verify()

"""Recompute the binding estimate and the full applied bias from the archived trajectories."""
import json
from pathlib import Path
import tempfile

import numpy as np

from assess import assess
from audit_bias import audit
from profile_terms import restraint_terms, contributions


HERE = Path(__file__).resolve().parent


def main():
    final = json.loads((HERE/"assessment.json").read_text())
    full = json.loads((HERE/"full_integration.json").read_text())
    profile = json.loads((HERE/"profile.json").read_text())
    tags = [r["run"] for r in final["runs"]]
    with tempfile.TemporaryDirectory() as work:
        output = Path(work)/"check.json"
        actual = assess(HERE, tags, final["discard_steps"], output)
        intervals = contributions(output.with_suffix(".csv"))
    np.testing.assert_allclose(actual["full"]["bind_kcal"],full["deltaG_bind_kcal"], atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(actual["bulk_kcal"],full["bulk_kcal"],atol=1.e-9, rtol=0.)
    for name in ("retained","full"):
        np.testing.assert_allclose(actual[name]["bind_kcal"],final[name]["bind_kcal"], atol=1.e-7, rtol=0.)
    for tag, record in zip(tags, actual["runs"]):
        bound = restraint_terms(HERE/("bound"+tag),actual["discard_steps"])
        np.testing.assert_allclose(bound["restraint_integral_kcal"],
                                   profile["bound_terms"][tag]["restraint_integral_kcal"],atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(sum(intervals[tag].values())+actual["bulk_kcal"],
                                   record["retained"]["bind_kcal"],atol=1.e-7,rtol=0.)
        for leg in ("bound","unbound"):
            x = audit(HERE/(leg+tag))
            if not x["passed"] or not x["counts_match"]:
                raise ValueError(f"{leg}{tag} failed ABF/WTM replay: {x}")
            print(leg+tag, x["samples"],"steps,",x["occupied_bins"],"bins, maximum bias error",
                  x["worst_applied_force_kJ"]["abs_error"])
    print("Binding estimate after the specified time exclusion (kcal/mol)",actual["retained"]["bind_kcal"])
    print("Full-trajectory sensitivity check (kcal/mol)",actual["full"]["bind_kcal"])
    print("All numerical replay checks passed. Equilibrium still requires independent assessment.")


if __name__=="__main__":
    main()

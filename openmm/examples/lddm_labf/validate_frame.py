"""Fixed-frame CUDA double checks for the two 4hbv120 paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from bulk_correction import read_restraints
from run_lddm import LIGAND, TEMPLATE, amber, start_geometry, prepare, render
from openmm_fep import FEPConfig, prepare_lambda_abf_system


def energy(state):
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def endpoint(system, xyz, platform, opts, alchemical):
    """Separate tabulated 12-6 LJ from PME and the 1-4 exceptions."""
    table, = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)
              and f.getNumTabulatedFunctions() == 2]
    table.setForceGroup(29)
    ctx = mm.Context(system, mm.VerletIntegrator(.001), platform, opts)
    ctx.setPositions(xyz)
    if alchemical:
        ctx.setParameter("lambda", 1.)
    return (energy(ctx.getState(getEnergy=True)), energy(ctx.getState(getEnergy=True, groups={29})))


def evaluate(leg, inputs, out, device):
    box, xyz, _ = start_geometry(inputs, leg, None)
    _, system, atoms = amber(inputs, leg, box)
    platform = mm.Platform.getPlatformByName("CUDA")
    opts = {"DeviceIndex": device, "Precision": "double", "DeterministicForces": "true"}
    h = 1.e-5
    test = [0.01, 0.33, 0.60, 0.85]
    grid = [0., 1.] + [x for l in test for x in (l-h, l, l+h)]
    data = {}
    all_forces = {}
    all_energies = {}
    all_ft = {}
    raw = []
    if leg == "bound":
        _, centers, constants = read_restraints(inputs / TEMPLATE, "gromacs")
        modes = ("off", "full", "coupled")
    else:
        modes = ("coupled",)
    for mode in modes:
        prefix = out / (leg + "_" + mode)
        cfg = prefix.with_suffix(".in")
        cfg.write_text(render(inputs, leg, 1, len(grid)-1, fixed=True, mode=mode))
        candidate = prepare(system, atoms, cfg, prefix, len(grid), 299)
        ctx = mm.Context(candidate, mm.VerletIntegrator(.001), platform, opts)
        ctx.setPositions(xyz)
        energies = {}
        forces = {}
        for step, lam in enumerate(grid):
            ctx.setStepCount(step)
            ctx.setParameter("lambda", lam)
            s = ctx.getState(getEnergy=True, getForces=True, getParameterDerivatives=True)
            energies[lam] = energy(s)
            if lam in [0., 1., *test]:
                forces[lam] = s.getForces(asNumpy=True).value_in_unit(
                    unit.kilojoule_per_mole/unit.nanometer)
            if mode == "coupled":
                raw.append(s.getEnergyParameterDerivatives()["lambda"])
        del ctx
        rows = [line.split() for line in prefix.with_suffix(".colvars.traj").read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        assert [int(r[0]) for r in rows] == list(range(len(grid)))
        assert np.allclose([float(r[-3]) for r in rows], grid, atol=1.e-11, rtol=0.)
        all_ft[mode] = {l: float(r[-2]) for l, r in zip(grid, rows)}
        all_energies[mode] = energies
        all_forces[mode] = forces
    u0 = 0.
    if leg == "bound":
        terms = {}
        for name, value in zip(LIGAND, rows[0][1:7]):
            d = float(value) * (10 if name == "r" else 1) - centers[name]
            if name in ("eulerPhi", "eulerPsi", "polarPhi"):
                d = (d+180) % 360 - 180
            terms[name] = 0.5 * constants[name] * d*d * 4.184
        data["U0_terms_kJ"] = terms
        u0 = sum(terms.values())
        data["U0_kJ"] = u0
        data["scaled_vs_controls"] = []
        for l in [0., *test, 1.]:
            off, full, scaled = [all_forces[m][l] for m in modes]
            eoff, efull, escale = [all_energies[m][l] for m in modes]
            data["scaled_vs_controls"].append({
                "lambda": l, "full_energy_error_kJ": efull-eoff-u0,
                "scaled_energy_error_kJ": escale-eoff-(1-l)*u0,
                "max_force_error_kJ_nm": float(np.max(np.abs((scaled-off)-(1-l)*(full-off)))),
                "ft_l_increment_error_kJ": all_ft["coupled"][l]-all_ft["off"][l]-u0})
    else:
        # The production PME uses order 4 (NAMD), while ordinary OpenMM uses
        # order 5. Compare the table directly and quantify both PME offsets.
        c = FEPConfig(alch_atoms=atoms, windows=[0., 1.], steps=[1],
                      alch_vdw_lambda_end=.7, alch_elec_lambda_start=.5, alch_decouple=False)
        p = prepare_lambda_abf_system(system, c)
        ref, table = endpoint(system, xyz, platform, opts, False)
        for order in (4, 5):
            p.alchemical_pme_force.setPMEInterpolationOrder(order)
            total, lj = endpoint(p.system, xyz, platform, opts, True)
            data[f"PME{order}_minus_amber_kJ"] = total-ref
            data[f"table{order}_minus_amber_kJ"] = lj-table
            if order == 4:
                data["driver_minus_same_order_kJ"] = all_energies["coupled"][1.]-total
    data["derivative_checks"] = []
    for l in test:
        fd = (energies[l+h]-energies[l-h])/(2*h)
        g = -all_ft["coupled"][l]
        data["derivative_checks"].append({
            "lambda": l, "dU_dlambda_kJ": g, "finite_difference_kJ": fd, "error_kJ": g-fd,
            "raw_minus_U0_kJ": raw[grid.index(l)] - u0})
    data["passed"] = (
        all(abs(row["error_kJ"]) < .01 and abs(row["dU_dlambda_kJ"]-row["raw_minus_U0_kJ"]) < .001
            for row in data["derivative_checks"])
        and all(abs(v) < 1.e-5 for row in data.get("scaled_vs_controls", [])
                for key, v in row.items() if key != "lambda")
        and all(abs(data.get(k, 0.)) < 1.e-5 for k in
                ("table4_minus_amber_kJ", "table5_minus_amber_kJ", "driver_minus_same_order_kJ")))
    data["checks_scope"] = "Fixed-frame derivatives, restraint scaling and table LJ. PME offsets are diagnostics."
    (out / (leg+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return data["passed"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="0")
    args = cli.parse_args()
    args.out.mkdir(parents=True)
    passed = [evaluate(leg, args.inputs, args.out, args.device) for leg in ("bound", "unbound")]
    if not all(passed):
        raise SystemExit("Some fixed-frame checks failed, inspect the JSON residuals")

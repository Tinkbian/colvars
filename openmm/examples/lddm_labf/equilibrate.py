"""Amber MC-NPT start for each leg. No adaptive bias or alchemical coupling."""
import argparse
import json
import statistics
import tempfile
from pathlib import Path

import openmm as mm
from openmm import app, unit
from openmm_colvars import ColvarsForce

from run_lddm import TEMP, amber, render, start_geometry


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--leg", choices=["bound", "unbound"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    start = cli.add_mutually_exclusive_group(required=True)
    start.add_argument("--smoke", action="store_true", help="use the packaged 4hbv120 geometry")
    start.add_argument("--pdb", type=Path, help="matching PDB, also supply --box-angstrom")
    cli.add_argument("--box-angstrom", type=float, nargs=3)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--sample", type=int, default=500, help="volume observation interval in steps")
    cli.add_argument("--save", type=int, default=5000, help="candidate frame interval")
    cli.add_argument("--device", default="0")
    cli.add_argument("--seed", type=int, default=4051)
    a = cli.parse_args()
    if min(a.steps, a.sample, a.save, a.seed) < 1 or a.steps % a.save or a.save % a.sample:
        cli.error("Use positive values, steps divisible by save, and save divisible by sample")
    if bool(a.pdb) != bool(a.box_angstrom):
        cli.error("--pdb and --box-angstrom are used together")
    if a.smoke:
        box, xyz, _ = start_geometry(a.inputs, a.leg, None)
    else:
        xyz = app.PDBFile(str(a.pdb)).positions
        box = [mm.Vec3(*(x if i == j else 0 for j in range(3)))
               for i, x in enumerate(a.box_angstrom)] * unit.angstrom
    topology, system, _ = amber(a.inputs, a.leg, box)
    a.out.mkdir(parents=True)
    if a.leg == "bound":
        # render(fixed=True) appends a final simple l variable. Remove it
        # and keep the two static protein restraints for equilibration.
        config = render(a.inputs, a.leg, a.save, a.save, fixed=True, mode="off").rsplit("colvar {", 1)[0]
        if config.count("harmonic {") != 2 or "alchLambda" in config:
            raise ValueError("Expected only two protein restraints")
        (a.out / "protein.in").write_text(config)
        cv = ColvarsForce.fromConfigString(config, str(a.out / "eq"))
        cv.setAlchemyEnabled(False)
        cv.setTargetTemperature(TEMP)
        system.addForce(cv)
    barostat = mm.MonteCarloBarostat(1.01325*unit.bar, TEMP*unit.kelvin, 50)
    barostat.setRandomNumberSeed(a.seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(TEMP*unit.kelvin, 1/unit.picosecond, 2*unit.femtosecond)
    integrator.setRandomNumberSeed(a.seed+1)
    sim = app.Simulation(topology, system, integrator, mm.Platform.getPlatformByName("CUDA"),
                         {"DeviceIndex": a.device, "Precision": "mixed"})
    sim.context.setPositions(xyz)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(TEMP*unit.kelvin, a.seed+2)
    history = []
    candidates = []
    with tempfile.TemporaryDirectory(dir=a.out) as staging:
        for step in range(a.sample, a.steps+1, a.sample):
            sim.step(a.sample)
            keep = step > a.steps//2 and step % a.save == 0
            state = sim.context.getState(getPositions=keep, getVelocities=keep)
            v = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
            history.append((step, v))
            if keep:
                path = Path(staging) / str(step)
                path.write_text(mm.XmlSerializer.serialize(state))
                candidates.append((step, v, path))
        tail = [v for step, v in history if step > a.steps//2]
        mean = statistics.mean(tail)
        best_step, volume, frame = min(candidates, key=lambda t: abs(t[1]-mean))
        frame.rename(a.out / "nvt_start.xml")
    summary = dict(leg=a.leg, steps=a.steps, dt_fs=2., seed=a.seed, temperature_K=TEMP,
                   pressure_bar=1.01325, second_half_mean_nm3=mean,
                   second_half_sd_nm3=statistics.pstdev(tail), selected_step=best_step,
                   selected_nm3=volume, observations=history)
    (a.out / "npt.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(a.leg, best_step, volume, flush=True)


if __name__ == "__main__":
    main()

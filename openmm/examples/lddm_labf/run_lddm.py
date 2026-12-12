"""Run one Amber BFEE WTM-lambdaABF leg using the patched chinfo OpenMM plugin."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time

import openmm as mm
from openmm import app, unit
from openmm_colvars import ColvarsForce
from openmm_fep import FEPAtoms, FEPConfig, prepare_lambda_abf_system


LIGAND = ("eulerTheta", "eulerPhi", "eulerPsi", "polarTheta", "polarPhi", "r")
PROTEIN = ("translation", "orientation")
TEMP = 300.0
TEMPLATE = "colvars_labf_gmx.in"


def render(inputs, leg, stride, period, *, fixed=False, mode="coupled"):
    """Use the BFEE nm/kJ template. Modes 'full' and 'off' are diagnostic controls."""
    source = (inputs / TEMPLATE).read_text(encoding="utf-8-sig")
    source = re.sub(r"(?m)#.*$", "", source)
    parts = re.split(r"(?im)^\s*(?=colvar\s*\{\s*name\s+l\s)", source, maxsplit=1)
    if len(parts) != 2 or re.search(r"(?i)\b(lambdaColvar|expandBoundaries)\b", source):
        raise ValueError("Expected the unscaled BFEE labf template with one final l block")
    bound, dynamics = parts
    found = []

    def switch(match):
        block = match.group()
        name = re.search(r"(?im)^\s*colvars\s+(\S+)\s*$", block)
        if not name:
            raise ValueError("Each BFEE harmonic must reference one CV")
        found.append(name[1])
        if name[1] in LIGAND:
            if mode == "off":
                return ""
            if mode == "coupled":
                return block[:-1] + "    lambdaColvar l\n}"
        return block

    bound = re.sub(r"(?i)\bharmonic\s*\{[^{}]*\}", switch, bound)
    if sorted(found) != sorted(LIGAND + PROTEIN):
        raise ValueError(f"Unexpected BFEE harmonic terms: {found}")
    if re.search(r"(?im)^\s*units\s+(?!gromacs\b)", bound):
        raise ValueError("Expected gromacs units")
    bound = re.sub(r"(?im)^\s*(units|colvarsTrajFrequency|colvarsRestartFrequency)\s+\S+", "", bound)
    if leg == "bound":
        for filename in ("complex.xyz", "complex.ndx"):
            filename_abs = str(inputs.resolve() / filename)
            if any(c.isspace() for c in filename_abs):
                raise ValueError("Use an input path without whitespace for Colvars")
            bound = bound.replace("../" + filename, filename_abs.replace("\\", "/"))
    else:
        bound = ""
    if fixed:
        dynamics = "colvar {\n name l\n lowerBoundary 0\n upperBoundary 1\n alchLambda {}\n}\n"
    dynamics = re.sub(r"(?im)^(\s*name\s+l)\s*$", r"\1\n outputTotalForce on\n outputAppliedForce on", dynamics)
    header = f"units gromacs\ncolvarsTrajFrequency {stride}\ncolvarsRestartFrequency {period}\n"
    return header + bound.strip() + "\n" + dynamics.strip() + "\n"


def start_geometry(inputs, leg, state):
    if state:
        start = mm.XmlSerializer.deserialize(state.read_text())
        return start.getPeriodicBoxVectors(), start.getPositions(), start.getVelocities()
    if leg == "bound":
        xsc = (inputs / "frame.xsc").read_text().strip().splitlines()[-1].split()
        box = [mm.Vec3(*map(float, xsc[i:i+3])) for i in (1, 4, 7)]
        pdb = inputs / "frame.pdb"
    else:
        # This BFEE snapshot has a dummy 1 A CRYST1. Use 000.2_eq_ligandOnly.conf.
        lengths = (80.58900451660156, 81.21199798583984, 81.12799835205078)
        box = [mm.Vec3(*(length if i == j else 0 for j in range(3)))
               for i, length in enumerate(lengths)]
        pdb = inputs / "ligandOnly_parmed.pdb"
    return box * unit.angstrom, app.PDBFile(str(pdb)).positions, None


def amber(inputs, leg, box):
    name, flag = ("complex", "fep.pdb") if leg == "bound" else ("ligandOnly", "fep_ligandOnly.pdb")
    top = app.AmberPrmtopFile(str(inputs / (name + ".parm7")))
    top.topology.setPeriodicBoxVectors(box)
    system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9*unit.nanometer,
                              switchDistance=0.8*unit.nanometer, constraints=app.HBonds,
                              rigidWater=True, ewaldErrorTolerance=1.e-5)
    system.setDefaultPeriodicBoxVectors(*box)
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setPMEParameters(3.123413/0.9, 84, 84, 84)
            f.setUseDispersionCorrection(False)
        if isinstance(f, mm.CustomNonbondedForce):
            f.setUseLongRangeCorrection(False)
    atoms = FEPAtoms.from_alch_file(str(inputs / flag), alch_col="B")
    n = sum(line.startswith(("ATOM  ", "HETATM")) for line in (inputs / flag).read_text().splitlines())
    if n != system.getNumParticles() or not atoms.grow or atoms.vanish:
        raise ValueError(f"{flag}: require topology order and B=+1 for a growing ligand")
    if leg == "bound":
        ndx = (inputs / "complex.ndx").read_text()
        group = re.search(r"(?im)^\s*\[\s*ligand\s*\]([^[]+)", ndx)
        group_ids = {int(i)-1 for i in group[1].split()} if group else set()
        heavy = {a.index for a in top.topology.atoms() if a.index in atoms.grow and a.element != app.element.hydrogen}
        if not group_ids or group_ids not in (heavy, set(atoms.grow)):
            raise ValueError("FEP flags disagree with the ligand group")
    return top.topology, system, atoms


def prepare(system, atoms, config_path, prefix, steps, seed, restart=False):
    config = FEPConfig(alch_atoms=atoms, windows=[0., 1.], steps=[steps],
                       alch_vdw_lambda_end=0.7, alch_elec_lambda_start=0.5,
                       alch_vdw_shift_coeff=5., alch_decouple=False, temperature=TEMP)
    cv = ColvarsForce(str(config_path), str(prefix), "lambda")
    cv.setAlchemyEnabled(True)
    cv.setLambdaDerivativeParameterName("dE_dlambda")
    cv.setTargetTemperature(TEMP)
    cv.setRandomSeed(seed)
    if restart:
        cv.setRestartInputPrefix(str(prefix) + ".colvars.state")
    p = prepare_lambda_abf_system(system, config, colvars_force=cv, lambda_parameter_name="lambda",
                                  lambda_derivative_parameter_name="dE_dlambda")
    p.alchemical_pme_force.setPMEInterpolationOrder(4)
    if any("Barostat" in f.__class__.__name__ for f in p.system.getForces()):
        raise RuntimeError("lambda-ABF requires NVT")
    return p.system


def minimize(system, positions, platform, props, seed):
    # setVelocitiesToTemperature can trigger a force evaluation. Initialize
    # velocities on the ordinary system, before alchLambda or ABF exists.
    ctx = mm.Context(system, mm.LangevinMiddleIntegrator(TEMP, 1., 0.002), platform, props)
    ctx.setPositions(positions)
    ctx.applyConstraints(1.e-6)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=200)
    ctx.setVelocitiesToTemperature(TEMP*unit.kelvin, seed)
    s = ctx.getState(getPositions=True, getVelocities=True)
    return s.getPositions(), s.getVelocities()


def cv_step(prefix):
    with Path(str(prefix) + ".colvars.state").open() as f:
        for line in f:
            match = re.fullmatch(r"\s*step\s+(\d+)\s*", line)
            if match:
                return int(match[1])
            if "}" in line:
                break
    raise ValueError("Missing Colvars checkpoint step")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--leg", choices=("bound", "unbound"), required=True)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", type=Path, help="matching NPT State XML with positions, velocities, box")
    source.add_argument("--smoke", action="store_true", help="4hbv120 test snapshots only")
    cli.add_argument("--start-lambda", type=float, default=1.,
                     help="diagnostic starts away from 1 require --smoke")
    cli.add_argument("--steps", type=int, required=True, help="target total steps including any restart")
    cli.add_argument("--period", type=int, default=5000)
    cli.add_argument("--stride", type=int, default=100)
    cli.add_argument("--dt-fs", type=float, default=2.)
    cli.add_argument("--seed", type=int, default=20261212)
    cli.add_argument("--device", default="0")
    cli.add_argument("--precision", choices=("mixed", "double"), default="mixed")
    cli.add_argument("--restart", action="store_true", help="reuse the same start options and increase --steps")
    a = cli.parse_args()
    if min(a.period, a.stride, a.steps, a.seed) < 1 or a.steps % a.period or a.period % a.stride:
        cli.error("Require positive seed, steps divisible by period and period divisible by stride")
    if not 0 < a.dt_fs <= 4:
        cli.error("dt-fs must be in (0,4], use 4 only for HMR topologies")
    if not 0 <= a.start_lambda <= 1 or (not a.smoke and a.start_lambda != 1):
        cli.error("Use lambda=1 for NPT inputs, [0,1] for smoke tests")
    a.out.mkdir(parents=True, exist_ok=a.restart)
    prefix = a.out / "labf"
    cfg = a.out / "colvars.in"
    manifest = a.out / "run.json"
    box, xyz, velocities = start_geometry(a.inputs, a.leg, a.state)
    top, system, atoms = amber(a.inputs, a.leg, box)
    if len(xyz) != top.getNumAtoms():
        raise ValueError("Coordinates and topology differ in atom count")
    text = render(a.inputs, a.leg, a.stride, a.period)
    params = {k: str(v) for k, v in vars(a).items() if k not in ("restart", "steps", "out")}
    params.update(n_atoms=len(xyz), grow=len(atoms.grow), openmm=mm.__version__,
                  box_nm=[list(row.value_in_unit(unit.nanometer)) for row in box],
                  input_sha256=hashlib.sha256(text.encode()+mm.XmlSerializer.serialize(system).encode()
                                             +repr(atoms.grow).encode()).hexdigest())
    if a.restart:
        if json.loads(manifest.read_text()) != params or cfg.read_text() != text:
            raise ValueError("Restart parameters or system changed")
        done = cv_step(prefix)
        if done >= a.steps:
            cli.error("Increase --steps above the saved step")
        # Colvars only keeps a single .BAK. Preserve earlier stride-1
        # segments for an independent check of ABF counts across restarts.
        segment = a.out / f"through_{done:015d}.traj"
        if not segment.exists():
            shutil.copyfile(a.out / "labf.colvars.traj", segment)
    else:
        done = 0
        cfg.write_text(text)
        manifest.write_text(json.dumps(params, indent=2) + "\n")
    platform = mm.Platform.getPlatformByName("CUDA")
    props = {"DeviceIndex": a.device, "Precision": a.precision}
    if a.smoke and not a.restart:
        xyz, velocities = minimize(system, xyz, platform, props, a.seed+2)
    # Colvars' Gaussian generator is not part of the OpenMM checkpoint.
    cv_seed = (a.seed+done-1) % 2147483646 + 1
    system = prepare(system, atoms, cfg, prefix, a.steps, cv_seed, a.restart)
    integrator = mm.LangevinMiddleIntegrator(TEMP*unit.kelvin, 1/unit.picosecond, a.dt_fs*unit.femtosecond)
    integrator.setRandomNumberSeed(a.seed+1)
    sim = app.Simulation(top, system, integrator, platform, props)
    chk = a.out / "labf.chk"
    if a.restart:
        sim.loadCheckpoint(str(chk))
        if sim.currentStep != done:
            raise RuntimeError("OpenMM and Colvars restart steps differ")
    else:
        sim.context.setPositions(xyz)
        sim.context.applyConstraints(1.e-6)
        sim.context.setVelocities(velocities)
        sim.context.applyVelocityConstraints(1.e-6)
        sim.context.setParameter("lambda", a.start_lambda)
    start = time.monotonic()
    with (a.out / "md.jsonl").open("a") as log:
        for step in range(done + a.period, a.steps+1, a.period):
            sim.step(step - sim.currentStep)
            # Colvars saves x_reported and v_reported from BEFORE its
            # extended update. Take the OpenMM snapshot before that update.
            lam = sim.context.getParameter("lambda")
            if not 0 <= lam <= 1:
                raise RuntimeError(f"Invalid lambda at step {step}")
            temp = a.out / "labf.chk.tmp"
            sim.saveCheckpoint(str(temp))
            row = dict(step=step, lambda_before=lam, cv_seed=cv_seed, elapsed_s=time.monotonic()-start)
            if step < a.steps:
                # Reach the boundary through a normal force evaluation.
                # An extra potential energy query would also advance lambda.
                sim.step(1)
            else:
                s = sim.context.getState(getEnergy=True)
                u = s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                ke = s.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                if not math.isfinite(u+ke):
                    raise RuntimeError(f"Nonfinite energy at step {step}")
                row.update(potential_kJ=u, kinetic_kJ=ke)
            if cv_step(prefix) != step:
                raise RuntimeError("Colvars did not save the matching step")
            temp.replace(chk)
            row = json.dumps(row)
            print(row, file=log, flush=True)
            print(row, flush=True)


if __name__ == "__main__":
    main()

"""Same-step alchemical harmonic restraints on a two-particle OpenMM system."""
import numpy as np
import openmm as mm
from openmm import unit
import pytest

import openmm_colvars
from openmm_colvars import ColvarsForce

pytestmark = pytest.mark.skipif(not hasattr(openmm_colvars, "AlchemicalPMEForce"),
                                 reason="Requires upstream alchemy hooks")


def _context(engine, tmp_path, *, coupled=True, extended=False, abf_first=False):
    dynamics = """
 extendedLagrangian on
 extendedMass 128
 extendedLangevinDamping 0
""" if extended else ""
    abf = """
abf {
 colvars l
 applyBias off
 stepZeroData off
 fullSamples 100
 outputFreq 4
}
""" if extended else ""
    switch = "lambdaColvar l" if coupled else ""
    # Two switchable terms share the same distance and lambda. A third term
    # on the same distance must stay fully active, including at lambda = 1.
    config = f"""
units gromacs
colvarsTrajFrequency 1
colvarsRestartFrequency 4
colvar {{
 name l
 width 0.125
 lowerBoundary 0
 upperBoundary 1
 outputTotalForce on
 subtractAppliedForce on
 {dynamics}
 alchLambda {{}}
}}
colvar {{
 name d
 width 0.5
 distance {{
  group1 {{ atomNumbers 1 }}
  group2 {{ atomNumbers 2 }}
 }}
}}
harmonic {{
 colvars d
 centers 0.25
 forceConstant 8
 {switch}
}}
harmonic {{
 colvars d
 centers 0.5
 forceConstant 4
 {switch}
}}
harmonic {{
 colvars d
 centers 0.125
 forceConstant 2
}}
{abf}
"""
    if abf_first:
        config = config.replace(abf, "").replace("harmonic {", abf + "\nharmonic {", 1)
    force = ColvarsForce.fromConfigString(config, str(tmp_path / "lddm"), "lambda")
    force.setAlchemyEnabled(True)
    force.setTargetTemperature(300)
    if hasattr(force, "setUseGpu"):
        force.setUseGpu(engine.use_gpu)

    system = mm.System()
    system.addParticle(12)
    system.addParticle(12)
    # A nonzero physical dU/dlambda must survive addition of the restraints.
    physical = mm.CustomBondForce("2*lambda")
    physical.addGlobalParameter("lambda", 0.0)
    physical.addEnergyParameterDerivative("lambda")
    physical.addBond(0, 1, [])
    system.addForce(physical)
    system.addForce(force)
    return mm.Context(system, mm.VerletIntegrator(0.001),
                      mm.Platform.getPlatformByName(engine.platform), engine.properties)


def _evaluate(context, step, distance):
    context.setStepCount(step)
    context.setPositions([[0, 0, 0], [distance, 0, 0]])
    return context.getState(getEnergy=True, getForces=True, getParameterDerivatives=True)


def _unscaled_energy(d):
    # Colvars divides the force constants by width**2.
    return 16*(d-0.25)**2 + 8*(d-0.5)**2


def _check_forces(state, d, scale, engine):
    slope = scale*(32*(d-0.25) + 16*(d-0.5)) + 8*(d-0.125)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    np.testing.assert_allclose(forces, [[slope, 0, 0], [-slope, 0, 0]],
                               atol=engine.tolerances[2], rtol=0)


@pytest.mark.parametrize("coupled", [True, False])
def test_fixed_lambda_energy_and_forces(engine, tmp_path, coupled):
    context = _context(engine, tmp_path, coupled=coupled)
    d = 0.75
    energies = {}
    for step, lam in enumerate((0, 0.25, 0.375, 0.5, 1)):
        context.setParameter("lambda", lam)
        state = _evaluate(context, step, d)
        scale = 1-lam if coupled else 1
        expected = 2*lam + scale*_unscaled_energy(d) + 4*(d-0.125)**2
        energies[lam] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert energies[lam] == pytest.approx(expected, abs=engine.tolerances[1], rel=0)
        _check_forces(state, d, scale, engine)
        assert context.getParameter("lambda") == lam
    # Even at full decoupling, the lambda force contains the unscaled E0.
    expected_force = (_unscaled_energy(d) if coupled else 0) - 2
    assert (energies[0.25]-energies[0.5])/0.25 == pytest.approx(
        expected_force, abs=8*engine.tolerances[1], rel=0)
    del context
    traj = np.genfromtxt(tmp_path / "lddm.colvars.traj", names=True)
    np.testing.assert_allclose(traj["ft_l"], expected_force, atol=engine.tolerances[1], rtol=0)


@pytest.mark.parametrize("abf_first", [False, True])
def test_extended_lambda_same_step_abf(engine, tmp_path, abf_first):
    context = _context(engine, tmp_path, extended=True, abf_first=abf_first)
    lam, velocity = 0.3125, 0.0
    context.setParameter("lambda", lam)
    lambdas, forces = [], []
    # Vary E0 on every step to detect a delayed contribution or stale accumulation.
    for step, d in enumerate((0.75, 0.5, 1.0, 0.625, 0.875)):
        lambdas.append(lam)
        forces.append(_unscaled_energy(d)-2)
        state = _evaluate(context, step, d)
        _check_forces(state, d, 1-lam, engine)
        # At dt=1 fs and zero damping the extended update reduces to leapfrog.
        velocity += forces[-1]/128
        lam += velocity
        assert context.getParameter("lambda") == pytest.approx(lam, abs=engine.tolerances[0], rel=0)
    del context

    traj = np.genfromtxt(tmp_path / "lddm.colvars.traj", names=True)
    np.testing.assert_allclose(traj["l"], lambdas, atol=max(1e-8, engine.tolerances[0]), rtol=0)
    np.testing.assert_allclose(traj["ft_l"], forces, atol=engine.tolerances[1], rtol=0)

    # ABF bins the current force at the pre-integration lambda, excluding step zero.
    bins = (np.array(lambdas[1:])*8).astype(int)
    counts = np.bincount(bins, minlength=8)
    sums = np.bincount(bins, weights=-np.array(forces[1:]), minlength=8)
    count = np.loadtxt(tmp_path / "lddm.count")
    grad = np.loadtxt(tmp_path / "lddm.grad")
    np.testing.assert_allclose(count[:, 0], (np.arange(8)+0.5)/8)
    np.testing.assert_array_equal(count[:, 1], counts)
    used = counts > 0
    np.testing.assert_allclose(grad[used, 1], sums[used]/counts[used],
                               atol=engine.tolerances[1], rtol=0)


def test_amber_table_lambda(engine):
    """Non-additive pair coefficients, with an unscaled environment pair."""
    from openmm_fep import FEPAtoms, FEPConfig, prepare_lambda_abf_system
    system = mm.System()
    nb = mm.NonbondedForce()
    table = mm.CustomNonbondedForce(
        "(a/r6)^2-b/r6; r6=r^6;a=acoef(type1, type2);b=bcoef(type1, type2);")
    table.addTabulatedFunction("acoef", mm.Discrete2DFunction(2, 2, [.001, .002, .002, .003]))
    table.addTabulatedFunction("bcoef", mm.Discrete2DFunction(2, 2, [.003, .005, .005, .004]))
    table.addPerParticleParameter("type")
    for t in (0, 1, 1):
        system.addParticle(12.)
        nb.addParticle(0., 1., 0.)
        table.addParticle([t])
    system.addForce(nb)
    system.addForce(table)
    config = FEPConfig(alch_atoms=FEPAtoms(grow=[0]), windows=[0., 1.], steps=[1],
                       alch_vdw_lambda_end=.7)
    p = prepare_lambda_abf_system(system, config)
    # Isolate the transformed table so this test is independent of PME kernels.
    rewritten, = [f for f in p.system.getForces() if isinstance(f, mm.CustomNonbondedForce)
                  and f.getNumTabulatedFunctions() == 2]
    only = mm.System()
    for _ in range(3):
        only.addParticle(12.)
    only.addForce(mm.XmlSerializer.clone(rewritten))
    ctx = mm.Context(only, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(engine.platform),
                     engine.properties)
    ctx.setPositions([[0, 0, 0], [.4, 0, 0], [0, .5, 0]])

    def exact(lam):
        s = min(1., lam/.7)
        r6 = (.4**2 + .5**2)**3
        result = (.003/r6)**2 - .004/r6
        for d in (.4, .5):
            r6 = (d*d+.05*(1-s))**3
            result += s*((.002/r6)**2 - .005/r6)
        return result

    for lam in (0., .35, .85, 1.):
        ctx.setParameter("lambda", lam)
        state = ctx.getState(getEnergy=True, getParameterDerivatives=True)
        assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(
            exact(lam), abs=3.e-6)
        if 0 < lam < 1:
            h = 1.e-5
            assert state.getEnergyParameterDerivatives()["lambda"] == pytest.approx(
                (exact(lam+h)-exact(lam-h))/(2*h), abs=5.e-6)
    table.setEnergyFunction(table.getEnergyFunction() + "extra=0;")
    with pytest.raises(NotImplementedError):
        prepare_lambda_abf_system(system, config)


def test_sparse_reordered_atoms_and_box_offsets(engine, tmp_path):
    """Non-contiguous atom IDs, shared atoms, reordering, and setPositions."""
    n = 257
    system = mm.System()
    box = np.array([[6., 0., 0.], [.45, 5.75, 0.], [.15, .2, 5.5]])
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(.9)
    nb.setUseDispersionCorrection(False)
    for _ in range(n):
        system.addParticle(12.)
        nb.addParticle(.001, .2, .001)
    system.addForce(nb)
    pairs = [(251, 2), (17, 251)]
    text = "units gromacs\ncolvarsTrajFrequency 0\ncolvarsRestartFrequency 0\n"
    for i, (a, b) in enumerate(pairs):
        text += f"""
colvar {{
 name sep{i}
 width 1
 distance {{
  forceNoPBC yes
  group1 {{ atomNumbers {a+1} }}
  group2 {{ atomNumbers {b+1} }}
 }}
}}
harmonic {{
 colvars sep{i}
 centers 0.3
 forceConstant 2
}}
"""
    cv = ColvarsForce.fromConfigString(text, str(tmp_path/"sparse"))
    cv.setAlchemyEnabled(False)
    cv.setForceGroup(30)
    system.addForce(cv)
    ig = mm.VerletIntegrator(.0002)
    ctx = mm.Context(system, ig, mm.Platform.getPlatformByName(engine.platform), engine.properties)
    ctx.setVelocities(np.zeros((n, 3)))
    grid = np.indices((7, 7, 7)).reshape(3, -1).T[:n]
    xyz = (grid+.25) @ box / 7
    for offset in (box[1]-box[2], np.zeros(3)):
        pose = xyz.copy()
        pose[251] += offset
        ctx.setPositions(pose)
        for steps in (0, 120):
            if steps:
                ig.step(steps)
            state = ctx.getState(getPositions=True, getForces=True, getEnergy=True, groups={30})
            pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            expected = np.zeros_like(pos)
            energy = 0.
            for a, b in pairs:
                dx = pos[b]-pos[a]
                r = np.sqrt(np.sum(dx**2))
                energy += (r-.3)**2
                f = 2*(r-.3)*dx/r
                expected[a] += f
                expected[b] -= f
            assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(
                energy, abs=engine.tolerances[1], rel=0)
            np.testing.assert_allclose(state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole/unit.nanometer), expected, atol=engine.tolerances[2], rtol=0)


def test_lambda_only_without_colvars_atoms(engine, tmp_path):
    """The water leg has no geometry and must still capture dU/dlambda."""
    text = """
units gromacs
colvarsTrajFrequency 1
colvarsRestartFrequency 2
colvar {
 name l
 lowerBoundary 0
 upperBoundary 1
 outputTotalForce on
 alchLambda {}
}
"""
    prefix = tmp_path/"noatoms"
    cv = ColvarsForce.fromConfigString(text, str(prefix), "lambda")
    cv.setAlchemyEnabled(True)
    system = mm.System()
    system.addParticle(12.)
    system.addParticle(12.)
    f = mm.CustomBondForce("4*lambda*r")
    f.addGlobalParameter("lambda", 0.)
    f.addEnergyParameterDerivative("lambda")
    f.addBond(0, 1, [])
    system.addForce(f)
    system.addForce(cv)
    ig = mm.VerletIntegrator(.001)
    ctx = mm.Context(system, ig, mm.Platform.getPlatformByName(engine.platform), engine.properties)
    ctx.setPositions([[0., 0., 0.], [.5, 0., 0.]])
    for i, lam in enumerate([.25, .5, .75]):
        ctx.setStepCount(i)
        ctx.setParameter("lambda", lam)
        en = ctx.getState(getEnergy=True, getForces=True)
        assert en.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(2*lam)
    del ctx
    x = np.loadtxt(str(prefix)+".colvars.traj")
    np.testing.assert_allclose(x[:, 1], [.25, .5, .75], atol=1.e-7, rtol=0)
    np.testing.assert_allclose(x[1:, 2], -2., atol=engine.tolerances[2], rtol=0)

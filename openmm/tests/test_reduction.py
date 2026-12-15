"""Compare the Colvars lambda force with OpenMM's independent derivative readout.

Run beside test_lddm.py with its engine fixture, or run this file directly
with the desired upstream plugin selected via PYTHONPATH.
"""
from pathlib import Path
import tempfile

import numpy as np
import openmm as mm
import openmm_colvars as cv
import pytest


PME, BOND, CV = 1, 2, 3
CONFIG = """
units gromacs
colvarsTrajFrequency 1
colvarsRestartFrequency 0
colvar {
 name sep
 width 1
 distance {
  group1 { atomNumbers 1 }
  group2 { atomNumbers 2 }
 }
}
colvar {
 name l
 lowerBoundary 0
 upperBoundary 1
 outputTotalForce on
 alchLambda {}
}
"""


def _system(prefix, extra):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    pme = cv.AlchemicalPMEForce()
    pme.setNonbondedMethod(pme.PME)
    pme.setCutoffDistance(.9)
    pme.setPMEParameters(3.2, 24, 24, 24)
    pme.setForceGroup(PME)
    for sign in (-1, 1):
        system.addParticle(12.)
        pme.addParticle(sign*.5, sign*.75, .28, .31, .2, .3)

    # A second source of dE/dlambda, and optionally an unrelated derivative
    # registered first. Any summation across columns will contaminate lambda.
    bond = mm.CustomBondForce("7*lambda^2+2*lambda*r" + ("+17*probe" if extra else ""))
    if extra:
        bond.addGlobalParameter("probe", .25)
        bond.addEnergyParameterDerivative("probe")
    bond.addGlobalParameter("lambda", 0.)
    bond.addEnergyParameterDerivative("lambda")
    bond.addBond(0, 1, [])
    bond.setForceGroup(BOND)
    system.addForce(bond)
    system.addForce(pme)
    # sep forces the selected-atom path without adding a restraint to ft_l.
    colvars = cv.ColvarsForce.fromConfigString(CONFIG, str(prefix), "lambda")
    colvars.setAlchemyEnabled(True)
    colvars.setForceGroup(CV)
    system.addForce(colvars)
    return system


def _check_reduction(tmp_path, platform, properties, extra):
    prefix = tmp_path / ("two_columns" if extra else "one_column")
    system = _system(prefix, extra)
    ctx = mm.Context(system, mm.VerletIntegrator(.001),
                     mm.Platform.getPlatformByName(platform), properties)
    atol = {"single": 2.e-4, "mixed": 2.e-6, "double": 1.e-8}[properties.get("Precision", "double")]
    # Omit the PME group between full evaluations. Colvars must then fall
    # back to the current bond derivative, even if a previous mirror exists.
    cases = (
        (.125, .5, {PME, BOND}),
        (.375, .625, {BOND}),
        (.75, .5625, {PME}),
        (.875, .6875, {PME, BOND}),
        (.25, .5, {BOND}),
        (.625, .5625, {PME, BOND}),
    )
    expected = []
    for step, (lam, distance, groups) in enumerate(cases):
        ctx.setStepCount(step)
        ctx.setPositions([[.25, .25, .25], [.25+distance, .25, .25]])
        ctx.setParameter("lambda", lam)
        # A physical-only call omits Colvars. It must not leave a staged
        # derivative for the next force evaluation, or advance the CV clock.
        reference = ctx.getState(getForces=True, getParameterDerivatives=True, groups=groups)
        raw = reference.getEnergyParameterDerivatives()["lambda"]
        assert np.isfinite(raw)
        if groups == {BOND}:
            assert raw == pytest.approx(14*lam+2*distance, abs=atol, rel=0)
        # An old mirror value must never become a substitute for a current sum.
        ctx.setParameter("dE_dlambda", 12345.)
        active = groups | {CV}
        if step % 2 == 0:
            # Same mode as integration: no explicit energy/derivative request.
            ctx.getState(getForces=True, groups=active)
        else:
            state = ctx.getState(getForces=True, getEnergy=True, getParameterDerivatives=True,
                                 groups=active)
            deriv = state.getEnergyParameterDerivatives()
            assert deriv["lambda"] == pytest.approx(raw, abs=atol, rel=0)
            if extra and BOND in groups:
                assert deriv["probe"] == pytest.approx(17., abs=atol, rel=0)
        # The Reference platform's mirror holds the PME component alone.
        if platform == "CUDA" and PME in groups:
            assert ctx.getParameter("dE_dlambda") == pytest.approx(raw, abs=atol, rel=0)
        expected.append([step, distance, lam, -raw])
    del ctx
    traj = np.loadtxt(str(prefix)+".colvars.traj")
    np.testing.assert_allclose(traj, expected, atol=atol, rtol=0)


@pytest.mark.parametrize("extra", [False, True], ids=["lambda", "probe-and-lambda"])
def test_lambda_reduction_and_partial_groups(engine, tmp_path, extra):
    if not hasattr(cv, "AlchemicalPMEForce"):
        pytest.skip("Requires upstream alchemical PME support")
    _check_reduction(tmp_path, engine.platform, engine.properties, extra)


def test_neighbor_list_retry_does_not_publish_invalid_lambda_force(engine, tmp_path):
    """A discarded CUDA force evaluation must not reach the Colvars cache."""
    if not hasattr(cv, "AlchemicalPMEForce"):
        pytest.skip("Requires upstream alchemy hooks")
    # OpenMM CUDA enables the custom pair list above 2000 particles. With
    # 64 blocks of 32 particles, the dense pose needs 2016 off-diagonal
    # tiles, exceeding the initial capacity of 20*64. Never pre-evaluate
    # the dense pose without Colvars: doing that would consume the retry.
    n = 2048
    system = mm.System()
    pairs = mm.CustomNonbondedForce("lambda/1048576")
    pairs.addGlobalParameter("lambda", 0.)
    pairs.addEnergyParameterDerivative("lambda")
    pairs.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    pairs.setCutoffDistance(.9)
    for _ in range(n):
        system.addParticle(12.)
        pairs.addParticle([])
    system.addForce(pairs)
    prefix = tmp_path / "retry"
    colvars = cv.ColvarsForce.fromConfigString(CONFIG, str(prefix), "lambda")
    colvars.setAlchemyEnabled(True)
    system.addForce(colvars)
    ctx = mm.Context(system, mm.VerletIntegrator(.001),
                     mm.Platform.getPlatformByName(engine.platform), engine.properties)
    grid = np.indices((16, 16, 8)).reshape(3, -1).T
    # First pose has no interacting pairs. For the next two poses every
    # pair lies inside the cutoff. All increments are exact powers of two.
    full = n*(n-1)/2/1048576
    expected = []
    for step, (spacing, exact) in enumerate(((1.125, 0.), (1/32, full), (1/32, full))):
        ctx.setStepCount(step)
        ctx.setPositions(grid*spacing)
        ctx.setParameter("lambda", .5)
        state = ctx.getState(getForces=True, getEnergy=True, getParameterDerivatives=True)
        raw = state.getEnergyParameterDerivatives()["lambda"]
        assert raw == pytest.approx(exact, abs=engine.tolerances[1], rel=0)
        expected.append([step, spacing, .5, -raw])
    del ctx
    traj = np.loadtxt(str(prefix)+".colvars.traj")
    np.testing.assert_allclose(traj, expected, atol=engine.tolerances[1], rtol=0)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["single", "mixed", "double"], default="mixed")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for extra in (False, True):
            _check_reduction(Path(tmp), "CUDA",
                             {"Precision": args.precision, "DeterministicForces": "true"}, extra)
            print("PASS", args.precision, "two columns" if extra else "one column")

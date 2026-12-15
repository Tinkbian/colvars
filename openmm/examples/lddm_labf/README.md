# Amber LDDM with WTM–λABF in OpenMM

This example couples six fitted BFEE ligand restraints to the alchemical
coordinate `l`. In the bound leg, each harmonic with `lambdaColvar l` contributes
`(1 − λ) U₀` to the energy and `+U₀` to the physical λ force in the same step.
The protein translation and orientation restraints remain at full strength.
The unbound leg omits all eight restraints. The fully interacting endpoint
is λ = 1.

## Inputs and setup

Build the [OpenMM plugin](../../README.md) from this branch and make
`openmm_colvars` and `openmm_fep` available to Python. The example drivers
target CUDA, OpenMM 8.6.1, Amber topologies and 300 K. The export and fitting
scripts were tested with BFEE2 3.2.1. Analysis uses NumPy and plots use
Matplotlib. Molecular systems, equilibrated states and trajectories must be
supplied separately. Use paths without spaces.

Work from this directory. After BFEE has updated the centers and fitted
the force constants, export the endpoint for the configured number of
windows. For example, with `WINDOWS = 120` and a BFEE project in `$BFEE`,
run the following in Bash.

```bash
python prepare_bfee.py "$BFEE" work/inputs --engine openmm \
    --full-strength "$BFEE/001_MoleculeBound/colvars_files/colvars_120.in" \
    --template fit_candidate/colvars_labf_gmx.in
```

The exporter takes the CV definitions, centers and spring constants from
the fitted endpoint. Only the λ, ABF and WTM blocks come from the template.
The two example templates use the same restraints and different sampling
settings. The faster settings in `estimate/fast/` are exploratory.
Check the PME grid, soft-core settings and atom selections for your system.

## Optional CUDA optimizations

Build the upstream backend with `-DOPENMM_COLVARS_ENABLE_CUDA_KERNELS=ON`.
The CUDA driver library is required at link time. The plugin transfers the
selected Colvars atoms and reduces the lambda derivative on the GPU.
The CV and bias calculations still run on the CPU.

To enable the optional PME optimizations, set these variables before
starting the driver in the same shell.

```bash
export OPENMM_LABF_PME_REUSE=1
export OPENMM_LABF_CACHE_Q=1
export OPENMM_LABF_SHORT_PME=1
```

`PME_REUSE` shares charges and their lambda derivatives with the direct
space kernel. It applies to mixed-precision CUDA PME with an electrostatic
lambda start of 0 or 0.5 and zero Lennard-Jones epsilon at both particle
endpoints in this force. Separate Lennard-Jones terms remain active.
`CACHE_Q` updates the block-aligned range containing the changing charges
and retains the original summation order. `SHORT_PME` skips redundant
grid indexing and buffer clears. Both require `PME_REUSE`.

All three options default to off. For a baseline run, unset the variables
and start a fresh process. The combination was tested on one GPU with
one `AlchemicalPMEForce`. Check energies, forces and lambda derivatives
at matching coordinates before using it with another system.

## Short checks

Supply matching OpenMM NPT states with positions, velocities and box vectors
for each leg in `$STATES`. To prepare them with `equilibrate.py`, supply a
matching `--pdb` and three box lengths via `--box-angstrom`. The `--smoke`
geometry and `reproduce.sh` are specific to the original example snapshots.

```bash
for leg in bound unbound; do
    if [ "$leg" = bound ]; then seed=6001; else seed=7001; fi
    python run_lddm.py --inputs work/inputs --leg "$leg" --out "work/$leg" \
        --state "$STATES/npt$leg/nvt_start.xml" --steps 20000 --stride 1 --seed "$seed"
done
python check_sampling.py work/bound work/unbound
python integrate_lddm.py --bound work/bound/labf --unbound work/unbound/labf \
    --bulk-from work/bound/colvars.in --min-count 1000
```

For a restart, repeat the original command with `--restart` and a larger
total `--steps`. Count a restarted simulation as one trajectory.
Use the ABF gradient or `−ft_l` with `subtractAppliedForce`. The engine
parameter derivative alone omits the restraint term. Each leg integrates
`A(0) − A(1)`. The binding estimate is the unbound integral minus the bound
integral plus the standard-state correction for the fitted restraints.
Insufficient bin counts produce exit code 2 and a null estimate. Even with
full coverage, check independent repeats, transitions and time dependence
before interpreting an estimate as converged.

## Repeats and tests

`bash estimate/run_pair.sh NEW_DIR INPUTS_AND_NPT` expects the original
example inputs under `inputs/` and states under `nptbound/` and
`nptunbound/`. It runs two pairs and checks the reconstructed bias.
Use `estimate/assess.py` for the correction derived from the actual
restraints. The diagnostic plot in `estimate/plot_estimate.py` assumes the
example correction, 50 bins, a 2 fs timestep and stride one.
`fit_candidate/generate.py`, `verify_results.py` and
`estimate/verify_estimate.py` are replay tools for the original archive
layout and require the corresponding external data.

Run the export, integration and estimator tests without a GPU.

```bash
python -B -m unittest discover -s . -v
python -B -m unittest discover -s estimate -v
```

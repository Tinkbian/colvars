#!/bin/bash
# Usage: bash reproduce.sh INPUTS NEW_DIRECTORY
# Requires the patched CUDA plugin on PYTHONPATH. This is a short test.
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
inputs=$(realpath -- "$1")
mkdir -- "$2"
cd -- "$2"
mkdir fitted
for file in complex.ndx complex.parm7 complex.xyz frame.pdb frame.xsc ligandOnly.parm7 ligandOnly_parmed.pdb fep.pdb fep_ligandOnly.pdb; do
    ln -s "$inputs/$file" "fitted/$file"
done
cp "$scripts/fit_candidate/colvars_labf_gmx.in" fitted/
python "$scripts/validate_frame.py" --inputs fitted --out fitframe >fitframe.log 2>&1
for leg in bound unbound; do
    if [[ $leg == bound ]]; then seed=6001; else seed=7001; fi
    python "$scripts/equilibrate.py" --leg "$leg" --inputs "$inputs" --smoke --out "npt$leg" \
        --steps 15000 --sample 500 --save 2500 --seed 5091 >"npt$leg.log" 2>&1
    option=()
    for end in 10000 15000 20000; do
        python "$scripts/run_lddm.py" --leg "$leg" --inputs fitted --out "${leg}Fit" \
            --state "npt$leg/nvt_start.xml" --period 5000 --stride 1 --seed "$seed" \
            --steps "$end" "${option[@]}" >"${leg}Fit$end.log" 2>&1
        option=(--restart)
    done
    python "$scripts/run_lddm.py" --leg "$leg" --inputs "$inputs" --out "${leg}Low" \
        --smoke --start-lambda 0.02 --steps 5000 --period 2500 --stride 1 --seed 4001 \
        >"${leg}Low.log" 2>&1
done
python "$scripts/check_sampling.py" boundFit unboundFit boundLow unboundLow >sampling.json
python "$scripts/bulk_correction.py" boundFit/colvars.in --temperature 300 >fitbulk.json
if python "$scripts/integrate_lddm.py" --bound boundFit/labf --unbound unboundFit/labf \
        --bulk-from boundFit/colvars.in --min-count 1000 >fit_integration.json; then
    echo "All bins meet the requested count. Independent convergence checks are still needed."
else
    status=$?
    if [[ $status != 2 ]] || ! grep -q '"coverage_complete": false' fit_integration.json; then exit "$status"; fi
    echo "Short test complete. Coverage is insufficient to estimate binding free energy."
fi

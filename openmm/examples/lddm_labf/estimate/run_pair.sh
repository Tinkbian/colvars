#!/bin/bash
# Reproduce the two-seed experiment on a single visible CUDA device.
# Usage: bash run_pair.sh NEW_WORK_DIRECTORY [PREVIOUS_INPUTS_AND_NPT]
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname "$scripts")
evidence=$(realpath -- "${2:-$root/evidence}")
mkdir -- "$1"
cd -- "$1"
mkdir fast
for file in complex.ndx complex.xyz complex.parm7 ligandOnly.parm7 fep.pdb fep_ligandOnly.pdb; do
    ln -s "$evidence/inputs/$file" "fast/$file"
done
cp "$scripts/fast/colvars_labf_gmx.in" fast/
for run in A B; do
    for leg in bound unbound; do
        case "$leg$run" in
            boundA) seed=160041 ;;
            unboundA) seed=170041 ;;
            boundB) seed=260041 ;;
            unboundB) seed=270041 ;;
        esac
        python -u "$root/run_lddm.py" --leg "$leg" --inputs fast --out "$leg$run" \
           --state "$evidence/npt$leg/nvt_start.xml" --steps 160000 --period 5000 \
           --stride 1 --seed "$seed" >"$leg$run.log" 2>&1
    done
done
python "$scripts/assess.py" . --runs A B --discard 40000 --out first_320ps.json
for run in A B; do
    for leg in bound unbound; do
        source_dir="$leg$run"
        resumed_dir="$leg${run}L"
        seed=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["seed"])' "$source_dir/run.json")
        cp -r -- "$source_dir" "$resumed_dir"
        python -u "$root/run_lddm.py" --leg "$leg" --inputs fast --out "$resumed_dir" \
           --state "$evidence/npt$leg/nvt_start.xml" --steps 240000 --period 5000 \
           --stride 1 --seed "$seed" --restart >"$resumed_dir.log" 2>&1
    done
done
python "$scripts/assess.py" . --runs AL BL --discard 40000 --out assessment.json
python "$scripts/audit_bias.py" boundAL unboundAL boundBL unboundBL >bias_audit.json
python "$scripts/profile_terms.py" . --assessment assessment.json >profile.json
python "$root/integrate_lddm.py" --bound boundAL/labf --bound boundBL/labf \
    --unbound unboundAL/labf --unbound unboundBL/labf --bulk-from boundAL/colvars.in \
    --min-count 1000 >full_integration.json

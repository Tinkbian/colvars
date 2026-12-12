"""Inspect the six BFEE restraints and contributions along lambda.

The derivative from the restraints is minus the *unscaled* harmonic
energy. Its integral here describes this path only. It must not be added
again when combining the legs, as the ABF gradient includes it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assess import KJ, audit, read_restraints
from bulk_correction import CVS


def restraint_terms(folder, discard):
    _, center, k = read_restraints(folder/"colvars.in")
    a = audit(folder,"bound")[0][discard:]
    values = np.empty((len(a),7))
    last = -1
    for path in [*sorted(folder.glob("through_*.traj")),folder/"labf.colvars.traj"]:
        with path.open() as f:
            for line in f:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "#":
                    if fields[2:9] != list(CVS)+["translation"]:
                        raise ValueError(f"Unexpected six-dimensional coordinates in {path}")
                    continue
                step = int(fields[0])
                if step <= last:
                    continue
                last = step
                if step > discard:
                    values[step-discard-1] = fields[1:8]
    if last != len(a)+discard or not np.isfinite(values).all():
        raise ValueError(f"Incomplete or nonfinite coordinates in {folder}")
    values[:,5:7] *= 10.
    disp = values[:,:6]-np.array([center[c] for c in CVS])
    for ix in (1,2,4):
        disp[:,ix] = (disp[:,ix]+180.)%360.-180.
    terms = .5*disp**2*np.array([k[c] for c in CVS])
    b = np.minimum((50*a[:,0]).astype(int),49)
    n = np.bincount(b, minlength=50)
    if min(n) == 0:
        raise ValueError("Incomplete lambda coverage")
    def integrate(y):
        return float(np.mean(np.bincount(b,weights=y,minlength=50)/n))
    contributions = {c:integrate(terms[:,i]) for i,c in enumerate(CVS)}
    high = a[:,0] >= .95
    # High-lambda geometry is a frame-weighted diagnostic, not a TI integral.
    # For angular distributions near the wrap point report circular means.
    angles = np.radians(values[high,:5])
    circular = np.degrees(np.arctan2(np.sin(angles).mean(axis=0),np.cos(angles).mean(axis=0)))
    return dict(bound_kcal=integrate(a[:,1]/KJ), restraint_integral_kcal=sum(contributions.values()),
                restraint_by_coordinate_kcal=contributions,
                high_lambda_angle_means_deg=dict(zip(CVS[:5],circular.tolist())),
                high_lambda_r_mean_A=float(values[high,5].mean()),
                high_lambda_count=int(high.sum()),
                remaining_alchemical_integral_kcal=integrate(a[:,1]/KJ-terms.sum(axis=1)),
                max_U0_kcal=float(terms.sum(axis=1).max()),
                r_A_percentiles_0_5_50_95_100=np.percentile(values[:,5],[0,5,50,95,100]).tolist(),
                protein_translation_max_A=float(values[:,6].max()))


def contributions(csv_path):
    import csv
    result = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            tag = row["run"]
            lam = float(row["lambda"])
            piece = "0_to_0.5" if lam < .5 else "0.5_to_0.7" if lam < .7 else "0.7_to_1"
            item = result.setdefault(tag,{})
            item[piece] = item.get(piece,0.)+float(row["bind_bin_without_bulk_kcal"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--assessment", type=Path, default=Path("assessment.json"))
    args = parser.parse_args()
    info = json.loads(args.assessment.read_text())
    result = dict(discard_steps=info["discard_steps"], segments_without_bulk_kcal=contributions(
        args.assessment.with_suffix(".csv")), bound_terms={})
    for record in info["runs"]:
        run = record["run"]
        r = restraint_terms(args.folder/("bound"+run),info["discard_steps"])
        result["bound_terms"][run] = r
        if abs(r["bound_kcal"]-record["retained"]["bound"]["kcal"]) > 1.e-7:
            raise ValueError("Bound integral mismatch")
        if abs(sum(result["segments_without_bulk_kcal"][run].values()) + info["bulk_kcal"]
               -record["retained"]["bind_kcal"]) > 1.e-7:
            raise ValueError("Segment integrals disagree with total")
    print(json.dumps(result,indent=2,allow_nan=False))

"""Compute BFEE's 1 M bulk restraint term for a BFEE six-CV template.

Example: python bulk_correction.py colvars_labf_gmx.in --units gromacs --temperature 300

Use the full-strength decoupled-endpoint restraints. BFEE's analytic expression
approximates the six harmonic integrals by Gaussians with the Jacobian at the
center. It assumes narrow distributions away from angular singularities and
r = 0. For the 1 -> 0 convention, add bulk_kcal in U - B + bulk_kcal only
when the bound gradient already includes the 1-lambda restraint derivative.
A fixed-restraint DDM run still needs its separate restraint leg.
"""
import argparse
import json
import math
from pathlib import Path


CVS = ("eulerTheta", "eulerPhi", "eulerPsi", "polarTheta", "polarPhi", "r")
KB_KCAL = 0.0019872041
STANDARD_VOLUME_A3 = 1661.0  # BFEE2 3.2.1, postTreatment.CSTAR


def template_blocks(text):
    """Read direct scalar fields in BFEE's line-oriented Colvars format."""
    depth = 0
    fields = {}
    for line in text.splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        key, *rest = line.split(maxsplit=1)
        key = key.lower()
        if depth == 0:
            if key == "units":
                yield "units", {"units": rest[0].lower() if rest else ""}
            if "{" in line:
                block = key
                fields = {}
        elif depth == 1 and rest and key in {
            "name", "width", "colvars", "centers", "forceconstant", "targetcenters",
            "targetforceconstant", "targetnumsteps",
        }:
            if key in fields:
                raise ValueError(f"Repeated {key} in {block}")
            fields[key] = rest[0]
        depth += line.count("{") - line.count("}")
        if depth < 0:
            raise ValueError("Unmatched closing brace in Colvars input")
        if depth == 0 and "}" in line:
            yield block, fields
    if depth:
        raise ValueError("Unclosed block in Colvars input")


def read_restraints(path, units=None):
    """Convert the six independent harmonic wells to degrees, angstrom and kcal/mol."""
    widths = {}
    wells = {}
    for block, fields in template_blocks(Path(path).read_text(encoding="utf-8-sig")):
        if block == "units":
            if units is not None and units != fields["units"]:
                raise ValueError("Input units disagree with the supplied units")
            units = fields["units"]
        elif block == "colvar" and fields.get("name") in CVS:
            name = fields["name"]
            if name in widths:
                raise ValueError(f"Duplicate CV {name}")
            widths[name] = float(fields.get("width", 1))
        elif block == "harmonic":
            name = fields.get("colvars", "")
            if not set(name.split()).intersection(CVS):
                continue
            if name not in CVS or name in wells:
                raise ValueError(f"Expected one harmonic per ligand CV, found {name!r}")
            if any(key.startswith("target") for key in fields):
                raise ValueError(f"Supply the full-strength static endpoint values for {name}")
            if "centers" not in fields or "forceconstant" not in fields:
                raise ValueError(f"Missing center or force constant for {name}")
            wells[name] = float(fields["centers"]), float(fields["forceconstant"])

    if units not in ("gromacs", "real"):
        raise ValueError("Specify --units gromacs (nm, kJ/mol) or --units real (angstrom, kcal/mol)")
    centers = {}
    constants = {}
    for name in CVS:
        if name not in wells or name not in widths:
            raise ValueError(f"Missing CV definition or harmonic restraint for {name}")
        center, k = wells[name]
        width = widths[name]
        if not all(map(math.isfinite, (center, k, width))) or k <= 0 or width <= 0:
            raise ValueError(f"Invalid center, width or force constant for {name}")
        scale = 10.0 if units == "gromacs" and name == "r" else 1.0
        centers[name] = center * scale
        constants[name] = k / (width * scale)**2 / (4.184 if units == "gromacs" else 1.0)
    return units, centers, constants


def bulk_correction(centers, constants, temperature):
    """Equivalent to BFEE2.postTreatment._alchemicalRestraintContributionBulk in real units."""
    theta, polar, r = centers["eulerTheta"], centers["polarTheta"], centers["r"]
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive in kelvin")
    if not (-90 < theta < 90 and 0 < polar < 180 and math.isfinite(r) and r > 0):
        raise ValueError("Require -90 < eulerTheta < 90, 0 < polarTheta < 180, r > 0")
    if any(not math.isfinite(constants[name]) or constants[name] <= 0 for name in CVS):
        raise ValueError("All six force constants must be finite and positive")

    rt = KB_KCAL * temperature
    jacobian = r**2 * math.cos(math.radians(theta)) * math.sin(math.radians(polar))
    # Five angle force constants convert from per degree² to per radian².
    log_sqrt_k = 0.5 * math.fsum(math.log(constants[name]) for name in CVS)
    log_sqrt_k += 5 * math.log(180 / math.pi)
    return rt * (math.log(8 * math.pi**2 * STANDARD_VOLUME_A3 / jacobian)
                 + log_sqrt_k - 3 * math.log(2 * math.pi * rt))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--units", choices=["real", "gromacs"], help="required unless declared in the config")
    parser.add_argument("--temperature", type=float, required=True, help="temperature in kelvin")
    args = parser.parse_args()
    try:
        units, centers, constants = read_restraints(args.config, args.units)
        correction = bulk_correction(centers, constants, args.temperature)
    except (OSError, ValueError, ArithmeticError) as error:
        parser.error(str(error))
    print(json.dumps({"input_units": units, "temperature_K": args.temperature,
                      "standard_volume_A3": STANDARD_VOLUME_A3,
                      "centers_deg_or_A": centers, "k_kcal_per_deg2_or_A2": constants,
                      "bulk_kcal": correction,
                      "lddm_cycle": "unbound_A0_minus_A1 - bound_A0_minus_A1 + bulk_kcal"},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

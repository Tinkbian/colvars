r"""Export a fitted BFEE3 Amber LDDM directory for run_lddm.py --state.

Run BFEE's 000_updateForceConstant.py first, after updating the centers.
Use the Nth file for WINDOWS=N, including the endpoint generated after the loop.
Example (from the parent of the BFEE directory):
  python prepare_bfee.py BFEE openmm_inputs --engine openmm \
      --full-strength BFEE/001_MoleculeBound/colvars_files/colvars_120.in \
      --template colvars_labf_gmx.in

The template supplies the lambda, ABF and well-tempered metadynamics blocks.
The NAMD endpoint supplies the CV definitions, centers and force constants.
The runner resolves ../complex.* and adds lambdaColvar only to the ligand terms.
"""
import argparse
import math
from pathlib import Path
import re
import shutil
import tempfile

if __package__:
    from .bulk_correction import CVS, read_restraints, template_blocks
else:
    from bulk_correction import CVS, read_restraints, template_blocks


PROTEIN = ("translation", "orientation")
INPUTS = ("complex.parm7", "complex.xyz", "complex.ndx", "fep.pdb",
          "fep_ligandOnly.pdb", "ligandOnly.parm7")


def _text(path):
    return Path(path).read_text(encoding="utf-8-sig")


def _check_endpoint(bfee, full_strength):
    leg = bfee / "001_MoleculeBound"
    script = leg / "000_updateForceConstant.py"
    windows = re.findall(r"(?m)^\s*WINDOWS\s*=\s*(\d+)\s*(?:#.*)?$", _text(script))
    if len(windows) != 1 or int(windows[0]) < 1:
        raise ValueError(f"Expected a positive WINDOWS value in {script}")
    expected = leg / "colvars_files" / f"colvars_{int(windows[0])}.in"
    if full_strength.resolve() != expected.resolve():
        raise ValueError(f"Expected the full-strength endpoint {expected}")
    _, centers, constants = read_restraints(full_strength, "real")
    if not (-90 < centers["eulerTheta"] < 90 and 0 < centers["polarTheta"] < 180 and centers["r"] > 0):
        raise ValueError("Invalid Euler, polar or distance center for BFEE bulk correction")
    intermediate = leg / "colvars.in.tmp"
    if intermediate.exists():
        fitted = {}
        for block, fields in template_blocks(_text(intermediate)):
            name = fields.get("colvars")
            if block == "harmonic" and name in CVS:
                k = fields.get("forceconstant", "")
                if not k.startswith("$afc_") or name in fitted:
                    raise ValueError(f"Invalid fitted constant for {name} in {intermediate}")
                fitted[name] = (float(fields.get("centers", "nan")), float(k[5:]))
        if fitted != {name: (centers[name], constants[name]) for name in CVS}:
            raise ValueError(f"Endpoint centers or force constants disagree with {intermediate}")


def _check_atoms(bfee, topology, flags):
    with (bfee / topology).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() == "%FLAG POINTERS":
                next(stream, "")
                count = int(next(stream, "")[:8])
                break
        else:
            raise ValueError(f"Missing Amber POINTERS in {topology}")
    ligand = {}
    n = 0
    with (bfee / flags).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            n += 1
            flag = float(line[60:66])
            if flag not in (0, 1):
                raise ValueError(f"{flags}: require B=0 or B=1 at atom {n}")
            if flag == 1:
                ligand[n] = line[12:16].strip()
    if n != count or not ligand:
        raise ValueError(f"{flags}: expected {count} atoms and a ligand with B=1")
    return count, ligand


def _validate_inputs(bfee):
    size, bound = _check_atoms(bfee, "complex.parm7", "fep.pdb")
    _, free = _check_atoms(bfee, "ligandOnly.parm7", "fep_ligandOnly.pdb")
    if list(bound.values()) != list(free.values()):
        raise ValueError("Bound and unbound ligand atom names or order differ")
    with (bfee / "complex.xyz").open(encoding="utf-8-sig") as xyz:
        if int(xyz.readline()) != size:
            raise ValueError("complex.xyz atom count disagrees with complex.parm7")
        xyz.readline()
        if sum(bool(line.strip()) for line in xyz) != size:
            raise ValueError("Incomplete complex.xyz")
    groups = {}
    for name, body in re.findall(r"\[\s*(\w+)\s*\]([^\[]*)", _text(bfee / "complex.ndx")):
        if name in groups:
            raise ValueError(f"Duplicate index group {name}")
        groups[name] = set(map(int, body.split()))
    for name in ("ligand", "protein", "reference"):
        if not groups.get(name) or min(groups[name]) < 1 or max(groups[name]) > size:
            raise ValueError(f"Invalid complex.ndx group {name}")
    # BFEE's saveNDX excludes name H*, while FEP flags include those atoms.
    heavy = {i for i, name in bound.items() if not name.startswith("H")}
    if groups["ligand"] not in (heavy, set(bound)) or groups["protein"].intersection(bound):
        raise ValueError("complex.ndx selection disagrees with fep.pdb")


def _vector(value, length, scale):
    items = [float(v) * scale for v in value.strip("()").split(",")]
    if len(items) != length or not all(map(math.isfinite, items)):
        raise ValueError(f"Invalid BFEE vector {value}")
    return "(" + ", ".join(format(v, ".16g") for v in items) + ")"


def _convert_harmonic(match):
    fields = {}
    for line in match[1].splitlines():
        if line.strip():
            key, value = line.strip().split(maxsplit=1)
            if key.lower() in fields:
                raise ValueError(f"Repeated field {key} in harmonic")
            fields[key.lower()] = value
    if set(fields) != {"colvars", "centers", "forceconstant"}:
        raise ValueError("Expected a static harmonic with one center and force constant")
    name = fields["colvars"]
    distance = name in ("r", "translation")
    k = float(fields["forceconstant"]) * (418.4 if distance else 4.184)
    if not math.isfinite(k) or k <= 0:
        raise ValueError(f"Invalid force constant for {name}")
    if name == "orientation":
        center = _vector(fields["centers"], 4, 1)
    else:
        value = float(fields["centers"]) / (10 if distance else 1)
        if not math.isfinite(value):
            raise ValueError(f"Invalid center for {name}")
        center = format(value, ".16g")
    return f"harmonic {{\n    colvars {name}\n    centers {center}\n    forceConstant {k:.16g}\n}}"


def _convert(full_strength, template):
    source = re.sub(r"(?m)#.*$", "", _text(full_strength))
    blocks = list(template_blocks(source))
    names = [fields.get("name", "") for kind, fields in blocks if kind == "colvar"]
    wells = [fields.get("colvars", "") for kind, fields in blocks if kind == "harmonic"]
    expected = sorted(CVS + PROTEIN)
    if sorted(names) != expected or sorted(wells) != expected:
        raise ValueError("Require six ligand CVs plus protein translation and orientation, each restrained once")
    if any(kind not in {"units", "colvar", "harmonic"} for kind, _ in blocks):
        raise ValueError("Unexpected bias in BFEE endpoint")
    if re.search(r"(?im)^\s*(width|extendedLagrangian|lambdaColvar|expandboundaries)\b", source):
        raise ValueError("Expected the static BFEE endpoint with unit CV widths")
    if re.findall(r"(?im)^\s*indexFile\s+(\S+)", source) != ["../complex.ndx"]:
        raise ValueError("Expected indexFile ../complex.ndx")
    if set(re.findall(r"(?im)^\s*refPositionsFile\s+(\S+)", source)) != {"../complex.xyz"}:
        raise ValueError("Expected BFEE references to ../complex.xyz")
    source = re.sub(r"(?im)^\s*units\s+real\s*$", "", source)
    source = re.sub(r"(?i)\bharmonic\s*\{([^{}]*)\}", _convert_harmonic, source)
    source, n = re.subn(r"(?i)\bdummyAtom\s*(\([^()]+\))",
                        lambda m: "dummyAtom " + _vector(m[1], 3, 0.1), source)
    if n != 1:
        raise ValueError("Expected one BFEE translation dummyAtom")
    protocol = re.sub(r"(?m)#.*$", "", _text(template))
    starts = list(re.finditer(r"(?im)^[ \t]*colvar\s*\{\s*name\s+l\s", protocol))
    if len(starts) != 1:
        raise ValueError("Expected a single final lambda CV named l")
    dynamics = protocol[starts[0].start():].strip()
    signature = [(kind, fields.get("name", fields.get("colvars"))) for kind, fields in template_blocks(dynamics)]
    if (signature != [("colvar", "l"), ("abf", "l"), ("metadynamics", "l")]
            or not re.search(r"(?i)\balchLambda\s*\{", dynamics)
            or not re.search(r"(?im)^\s*wellTempered\s+(on|yes|true)\s*$", dynamics)
            or re.search(r"(?i)\b(expandboundaries|lambdaColvar)\b", dynamics)):
        raise ValueError("Expected a WTM-lambdaABF template with hard boundaries")
    return "units gromacs\n" + source.strip() + "\n\n" + dynamics + "\n"


def prepare_bfee(bfee_dir, output_dir, *, full_strength, template, engine="openmm"):
    """Post-fit export hook for BFEE inputGenerator. Return the new input directory."""
    if engine != "openmm":
        raise ValueError("Only the OpenMM export is supported")
    bfee, output = Path(bfee_dir).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    full_strength = Path(full_strength)
    _check_endpoint(bfee, full_strength)
    _validate_inputs(bfee)
    config = _convert(full_strength, template)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        folder = Path(staging) / "inputs"
        folder.mkdir()
        for name in INPUTS:
            shutil.copyfile(bfee / name, folder / name)
        for name in ("run_lddm.py", "equilibrate.py", "integrate_lddm.py",
                     "bulk_correction.py", "check_sampling.py"):
            shutil.copyfile(Path(__file__).with_name(name), folder / name)
        (folder / "colvars_labf_gmx.in").write_text(config, encoding="utf-8")
        folder.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bfee_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--full-strength", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--engine", choices=["openmm"], default="openmm")
    args = parser.parse_args()
    try:
        print(prepare_bfee(**vars(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

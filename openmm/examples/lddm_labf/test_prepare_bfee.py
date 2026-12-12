"""Run with python -m unittest discover -s lddm_labf -p test_prepare_bfee.py."""
from pathlib import Path
import tempfile
import unittest

from bulk_correction import CVS, read_restraints
from prepare_bfee import INPUTS, prepare_bfee


def endpoint():
    parts = ["colvarsTrajFrequency 50", "colvarsRestartFrequency 5000", "indexFile ../complex.ndx"]
    for cv in CVS:
        if cv == "r":
            component = "distance {\n group1 { indexGroup reference }\n group2 { indexGroup ligand }\n}"
        else:
            component = f"{cv} {{\n atoms {{\n indexGroup ligand\n refpositionsfile ../complex.xyz\n }}\n}}"
        parts.append(f"colvar {{\n name {cv}\n {component}\n}}")
    for cv, center, k in zip(CVS, [-21.5, -4.5, 0.5, 99.5, -9.5, 15.55], [0.125, 0.2, 0.3, 0.4, 0.5, 7.3]):
        parts.append(f"harmonic {{\n colvars {cv}\n forceConstant {k}\n centers {center}\n}}")
    parts.append("""colvar {
 name translation
 distance {
  group1 { indexGroup protein }
  group2 {
   dummyAtom (-2.0, 5.0, 9.0)
  }
 }
}
harmonic {
 colvars translation
 centers 0
 forceConstant 100
}
colvar {
 name orientation
 orientation {
   atoms { indexGroup protein }
   refPositionsFile ../complex.xyz
 }
}
harmonic {
 colvars orientation
 centers (1, 0, 0, 0)
 forceConstant 2000
}""")
    return "\n".join(parts)


PROTOCOL = """colvar {
 name l
 width 0.02
 lowerBoundary 0
 upperBoundary 1
 reflectingLowerBoundary
 reflectingUpperBoundary
 extendedLagrangian on
 subtractAppliedForce
 alchLambda {}
}
abf {
 colvars l
 FullSamples 1000
}
metadynamics {
 colvars l
 hillWeight 0.05
 hillWidth 3
 wellTempered on
 biasTemperature 4000
}
"""


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bfee = self.root / "BFEE"
        self.out = self.root / "openmm"
        leg = self.bfee / "001_MoleculeBound"
        self.full = leg / "colvars_files" / "colvars_120.in"
        self.full.parent.mkdir(parents=True)
        self.full.write_text(endpoint())
        (leg / "000_updateForceConstant.py").write_text("WINDOWS = 120\n")
        self.fitted = leg / "colvars.in.tmp"
        self.fitted.write_text(endpoint().replace("forceConstant ", "ForceConstant $afc_", 6))
        self.template = self.root / "colvars_labf_gmx.in"
        self.template.write_text(endpoint().replace("15.55", "1.31") + "\n\n# Lambda CV\n" + PROTOCOL)
        for top, flags, names in (("complex", "fep", ["CA", "C1", "H1"]),
                                  ("ligandOnly", "fep_ligandOnly", ["C1", "H1"])):
            (self.bfee / (top+".parm7")).write_text(f"%FLAG POINTERS\n%FORMAT(10I8)\n{len(names):8d}\n")
            (self.bfee / (flags+".pdb")).write_text("".join(
                f"ATOM  {i:5d} {atom:4s}".ljust(60) + f"{float(atom != 'CA'):6.2f}\n"
                for i, atom in enumerate(names, 1)))
        (self.bfee / "complex.xyz").write_text("3\n\nC 0 0 0\nC 1 2 3\nH 1 2 4\n")
        (self.bfee / "complex.ndx").write_text("[ protein ]\n1\n[ ligand ]\n2\n[ reference ]\n1\n")

    def export(self):
        return prepare_bfee(self.bfee, self.out, full_strength=self.full, template=self.template)

    def test_engine_extension(self):
        from importlib.util import find_spec
        if find_spec("BFEE2") is None:
            self.skipTest("BFEE2 is required to exercise the inputGenerator subclass")
        from inputGenerator import inputGenerator
        generator = inputGenerator()
        self.assertTrue(callable(generator.generateNAMDAlchemicalFiles))
        path = generator.generateLDDMFiles(self.bfee, self.out, engine="openmm",
                                           full_strength=self.full, template=self.template)
        for name in ("run_lddm.py", "equilibrate.py", "bulk_correction.py",
                     "integrate_lddm.py", "check_sampling.py"):
            self.assertTrue((path/name).is_file())

    def test_roundtrip_and_no_overwrite(self):
        folder = self.export()
        for name in INPUTS:
            self.assertEqual((folder / name).read_bytes(), (self.bfee / name).read_bytes())
        converted = folder / "colvars_labf_gmx.in"
        units, centers, constants = read_restraints(converted)
        self.assertEqual(units, "gromacs")
        _, original, fitted = read_restraints(self.full, "real")
        for name in CVS:
            self.assertAlmostEqual(centers[name], original[name])
            self.assertAlmostEqual(constants[name], fitted[name])
        text = converted.read_text()
        self.assertIn("dummyAtom (-0.2, 0.5, 0.9)", text)
        self.assertIn("forceConstant 41840", text)
        self.assertIn("forceConstant 8368", text)
        self.assertIn("../complex.xyz", text)
        self.assertTrue(text.endswith(PROTOCOL))
        self.assertNotIn("lambdaColvar", text)
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.full.read_text(), endpoint())

    def test_partial_window_or_stale_fit_rejected(self):
        wrong = self.full.with_name("colvars_119.in")
        wrong.write_text(endpoint())
        with self.assertRaisesRegex(ValueError, "full-strength"):
            prepare_bfee(self.bfee, self.out, full_strength=wrong, template=self.template)
        self.fitted.write_text(self.fitted.read_text().replace("$afc_7.3", "$afc_8.3"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.export()
        self.assertFalse(self.out.exists())

    def test_rejects_rmsd_or_ti_and_incompatible_protocol(self):
        for invalid in (endpoint() + "\nharmonic {\n colvars RMSD\n centers 0\n forceConstant 1\n}",
                        endpoint().replace("forceConstant 7.3", "targetForceConstant 7.3"),
                        endpoint().replace("forceConstant 7.3", "forceConstant nan")):
            self.full.write_text(invalid)
            with self.assertRaises(ValueError):
                self.export()
        self.full.write_text(endpoint())
        self.template.write_text(PROTOCOL.replace("wellTempered on", "wellTempered off"))
        with self.assertRaisesRegex(ValueError, "WTM"):
            self.export()
        self.assertFalse(self.out.exists())

    def test_mismatched_topology_or_ligand_selection(self):
        (self.bfee / "complex.ndx").write_text("[ protein ]\n1\n[ ligand ]\n3\n[ reference ]\n1\n")
        with self.assertRaisesRegex(ValueError, "selection"):
            self.export()
        (self.bfee / "ligandOnly.parm7").write_text("%FLAG POINTERS\n%FORMAT(10I8)\n       5\n")
        with self.assertRaisesRegex(ValueError, "5 atoms"):
            self.export()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()

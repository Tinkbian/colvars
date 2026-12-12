"""Run with python -m unittest discover -s lddm_labf (BFEE2 check optional)."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from bulk_correction import CVS, bulk_correction, read_restraints


class BulkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"colvars.in"
        blocks = ["units gromacs"]
        for name, center in zip(CVS, [0, 0, 0, 99, -10, 1.31]):
            k = 4184 if name == "r" else 0.4184
            blocks.append(f"colvar {{\n name {name}\n component {{\n name inner\n }}\n}}")
            blocks.append(f"harmonic {{\n colvars {name}\n forceConstant {k}\n centers {center}\n}}")
        blocks.append("harmonic {\n colvars translation\n forceConstant 41840\n centers 0\n}")
        self.text = "\n".join(blocks)
        self.path.write_text(self.text)

    def test_template_and_width(self):
        units, centers, constants = read_restraints(self.path)
        self.assertEqual(units, "gromacs")
        self.assertAlmostEqual(centers["r"], 13.1)
        self.assertAlmostEqual(constants["r"], 10)
        self.assertAlmostEqual(constants["polarPhi"], 0.1)
        self.assertEqual(len(constants), 6)
        self.assertAlmostEqual(bulk_correction(centers, constants, 300), 10.924836883653398)
        self.path.write_text(self.text.replace(" name r\n", " name r\n width 2\n"))
        self.assertAlmostEqual(read_restraints(self.path)[2]["r"], 2.5)

    def test_input_checks(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            read_restraints(self.path, "real")
        _, centers, constants = read_restraints(self.path)
        with self.assertRaisesRegex(ValueError, "eulerTheta"):
            bulk_correction(dict(centers, eulerTheta=90), constants, 300)
        self.path.write_text(self.text.replace("colvars r\n", "colvars other\n"))
        with self.assertRaisesRegex(ValueError, "Missing"):
            read_restraints(self.path)
        self.path.write_text(self.text.replace("forceConstant 4184\n", "forceConstant -10\n"))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            read_restraints(self.path)

    @unittest.skipUnless(find_spec("BFEE2"), "BFEE2 installation required for cross-check")
    def test_against_installed_bfee(self):
        from BFEE2.postTreatment import postTreatment
        from BFEE2.third_party.py_bar import ColvarsParser

        _, centers, constants = read_restraints(self.path)
        for temperature, theta, polar, r in [(300, 0, 99, 13.1), (310, -21.5, 99.5, 15.55)]:
            centers.update(eulerTheta=theta, polarTheta=polar, r=r)
            params = [theta, polar, r, *(constants[n] for n in CVS)]
            expected = postTreatment(temperature, "namd")._alchemicalRestraintContributionBulk(*params)
            result = bulk_correction(centers, constants, temperature)
            self.assertAlmostEqual(result, expected, places=12)
            if temperature == 300:
                lddm = ColvarsParser._alchemicalRestraintContributionBulk(None, *params)
                self.assertAlmostEqual(result, lddm, places=12)


if __name__ == "__main__":
    unittest.main()

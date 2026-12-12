"""Run with python -m unittest discover -s lddm_labf."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from integrate_lddm import integrate_leg


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def make_grid(self, name, gradients, counts=(7, 2), units="real"):
        prefix = self.folder / name
        for suffix, values in (("grad", gradients), ("count", counts)):
            Path(f"{prefix}.abf1.{suffix}").write_text(
                f"# 1\n# 0 0.5 2 0\n\n0.25 {values[0]}\n0.75 {values[1]}\n")
        if units:
            Path(f"{prefix}.colvars.state").write_text("configuration {\n  units "+units+"\n}\n")
        return prefix

    def cli(self, *args, status=0):
        script = Path(__file__).with_name("integrate_lddm.py")
        run = subprocess.run([sys.executable, "-B", script, *args], capture_output=True, text=True)
        self.assertEqual(run.returncode, status, run.stderr)
        return json.loads(run.stdout)

    def test_full_bins_signed_correction_and_independent_errors(self):
        b1 = self.make_grid("site.1", (-6, -10))
        b2 = self.make_grid("site.2", (-10, -14))
        u1 = self.make_grid("solvent.1", (-4.184, -12.552), units="gromacs")
        u2 = self.make_grid("solvent.2", (-12.552, -20.92), units="gromacs")
        result = self.cli("--bound", b1, "--bound", b2, "--unbound", u1, "--unbound", u2,
                          "--bulk-kcal", "2.5")
        self.assertAlmostEqual(result["deltaG_bind_kcal"], -10 + 3 + 2.5)
        self.assertAlmostEqual(result["sem_kcal"], 5**0.5)
        self.assertIsNone(self.cli("--bound", b1, "--unbound", u1)["deltaG_bind_kcal"])

    def test_zero_count_or_low_coverage_never_returns_complete_estimate(self):
        site = self.make_grid("site", (-1, 0), counts=(100, 0))
        bulk = self.make_grid("bulk", (1, 1))
        result = self.cli("--bound", site, "--unbound", bulk, "--bulk-kcal", "1", status=2)
        self.assertIsNone(result["deltaG_bind_kcal"])
        self.assertEqual(result["legs"]["bound"]["runs"][0]["under_sampled_bin_centers"], [0.75])
        self.assertIsNone(integrate_leg(bulk, min_count=3)["A0_minus_A1_kcal"])

    def test_grid_and_units_validation(self):
        path = self.make_grid("test", (0, 2), units=None)
        with self.assertRaisesRegex(ValueError, "missing units"):
            integrate_leg(path)
        self.assertEqual(integrate_leg(path, "real")["A0_minus_A1_kcal"], -1)
        path = self.make_grid("test", (0, 2))
        with self.assertRaisesRegex(ValueError, "unexpected units"):
            integrate_leg(path, "gromacs")
        Path(f"{path}.abf1.count").write_text("# 1\n# 0 0.5 2 0\n0.25 2\n0.65 3\n")
        with self.assertRaisesRegex(ValueError, "unexpected lambda center"):
            integrate_leg(path)


if __name__ == "__main__":
    unittest.main()

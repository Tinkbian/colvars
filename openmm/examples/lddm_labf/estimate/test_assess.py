"""Test the estimator independently of the OpenMM simulation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from assess import KJ, block_sensitivity, estimate, interval, passage, read_trajectory, summarize


class MatchedEstimateTests(unittest.TestCase):
    @staticmethod
    def series(kcal):
        # Unequal occupancy requires averaging the derivative within each
        # bin first. The exact mean over all midpoint bins is kcal.
        centers = (np.arange(50)+.5)/50
        x = np.repeat(centers, np.arange(1,51))
        return np.stack([x, (kcal+x-.5)*KJ, np.full_like(x,888.)],axis=1)

    def test_discard_sign_bias_and_units(self):
        a = np.vstack([self.series(999),self.series(90)])
        b = np.vstack([self.series(-999),self.series(75)])
        x = interval({"bound":a,"unbound":b},len(a)//2,len(a),10)
        self.assertAlmostEqual(x["bind_kcal"],-5.)
        self.assertEqual(x["bound"]["min_count"],1)
        self.assertEqual(estimate(a[1:len(a)//2])["kcal"],None)

    def test_error_estimates(self):
        a = [self.series(i) for i in (4,5,6)]
        b = [self.series(i) for i in (1,2,3)]
        runs = [{"retained":interval({"bound":x, "unbound":y},0,len(x),1.)}
                for x,y in zip(a,b)]
        result = summarize(runs,1.,"retained")
        self.assertAlmostEqual(result["bind_kcal"],-2.)
        self.assertAlmostEqual(result["sem_kcal"],(2./3.)**.5)
        blocks = block_sensitivity(np.vstack(a),len(a[0]))
        self.assertAlmostEqual(blocks["jackknife_kcal"],(1./3.)**.5)

    def test_roundtrips(self):
        l = np.array([.01,.97,.98,.2,.01,.01,.5,.98,.99,.98,.01])
        self.assertEqual(passage(l[:,None]),{"low_to_high_or_back":4,"high_low_high":1})

    def test_segment_and_stride_validation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path/"labf.abf1.count").write_text("# 1\n# 0 0.5 2 0\n0.25 1\n0.75 1\n")
            header = "# step l ft_l fa_l\n"
            (path/"through_001.traj").write_text(header+"0 1 0 0\n1 .25 42 -3\n")
            current = path/"labf.colvars.traj"
            current.write_text(header+"1 .25 10 0\n2 .75 9 0\n")
            np.testing.assert_allclose(read_trajectory(path)[:,1],[42,9])
            current.write_text(header+"1 .21 10 0\n2 .75 9 0\n")
            with self.assertRaises(ValueError):
                read_trajectory(path)


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np
from cs163_rfi.inference_benchmark import latency_statistics

class TimingChecks(unittest.TestCase):
    def test_latency_units_and_percentiles(self):
        r=latency_statistics([1,2,3]);self.assertEqual(r['median_ms'],2);self.assertEqual(r['mean_ms'],2);self.assertAlmostEqual(r['p95_ms'],2.9);self.assertEqual(r['samples'],3)
    def test_reject_invalid_measurements(self):
        for values in [[],[0],[np.inf],[-1],[[1,2]]]:
            with self.assertRaises(ValueError):latency_statistics(values)
if __name__=='__main__':unittest.main()

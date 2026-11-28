import unittest
from cs163_rfi.batch_inference_benchmark import batch_metrics

class BatchUnits(unittest.TestCase):
    def test_latency_and_throughput_use_full_batch(self):
        r=batch_metrics([180,200,220],20)
        self.assertEqual(r['batch_latency']['median_ms'],200)
        self.assertEqual(r['amortized_ms_per_image'],10)
        self.assertEqual(r['images_per_second'],100)
    def test_invalid_batch_rejected(self):
        for b in [0,-1,1.5]:
            with self.assertRaises(ValueError):batch_metrics([10],b)

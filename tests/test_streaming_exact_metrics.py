"""Synthetic all-pixel streaming AP oracles; no external datasets."""
import unittest
import warnings
import torch
import numpy as np
from sklearn.metrics import average_precision_score
from cs163_rfi.exact_metrics import StreamingAveragePrecision


class StreamingExactMetricsChecks(unittest.TestCase):
    def test_sklearn_partition_order_oracles(self):
        rng = np.random.RandomState(163)
        checks = 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for n in [1, 2, 23, 1009, 100003]:
                for mode in ['random', 'ties', 'bool', 'extreme', 'ones', 'zeros', 'equal']:
                    x = rng.normal(size=n).astype(np.float32)
                    y = rng.randint(0, 2, n).astype(bool)
                    if mode == 'ties': x = rng.randint(-3, 4, n).astype(np.float32)
                    if mode == 'bool': x = rng.randint(0, 2, n).astype(bool)
                    if mode == 'extreme': x = rng.choice(np.array([-1e30,-1000,0,1000,1e30],np.float32),n)
                    if mode == 'ones': y[:] = True
                    if mode == 'zeros': y[:] = False
                    if mode == 'equal': x[:] = 1
                    expected = average_precision_score(y,x)
                    positives=x[y]; negatives=x[~y]
                    for chunk_size in [1, 7, 257, max(1,n)]:
                        if n>10000 and chunk_size==1: continue
                        order=rng.permutation(len(negatives))
                        chunks=[negatives[order[i:i+chunk_size]] for i in range(0,len(negatives),chunk_size)]
                        positive_parts=np.array_split(positives,3)
                        for presorted in [False,True]:
                            accumulator=StreamingAveragePrecision.from_positive_chunks(positive_parts[::-1])
                            for chunk in chunks[::-1]:
                                accumulator.update_negative(np.sort(chunk) if presorted else chunk,sorted=presorted)
                            actual=accumulator.finalize()
                            np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=2e-14)
                            assert accumulator.positive_pixels==y.sum()
                            assert accumulator.negative_pixels==(~y).sum()
                            assert accumulator.finalize()==actual
                            checks+=1
        try:
            StreamingAveragePrecision(np.array([1.],np.float32)).update_negative(np.array([2.,1.],np.float32),sorted=True)
            raise AssertionError('unsorted accepted')
        except ValueError: pass

    def test_int64_negative_counts_exceed_int32(self):
        # Exact sufficient counts for billions of repeated negatives without
        # materializing them. Bucket i+1 includes negatives tied at threshold i.
        high_count = 2**31 + 17
        low_count = 2**31 + 43
        accumulator = StreamingAveragePrecision(np.array([1., 2., 2.], np.float32))
        accumulator.negative_buckets[:] = torch.tensor(
            [low_count, 101, high_count + 5], dtype=torch.int64)
        accumulator.negative_pixels = low_count + 101 + high_count + 5
        expected = average_precision_score(
            [1, 1, 1, 0, 0, 0, 0], [1., 2., 2., 0., 1., 2., 3.],
            sample_weight=[1, 1, 1, low_count, 101, high_count, 5])
        self.assertGreater(accumulator.negative_pixels, 2**32)
        self.assertEqual(accumulator.negative_buckets.dtype, torch.int64)
        np.testing.assert_allclose(accumulator.finalize().item(), expected,
                                   rtol=2e-14, atol=0.)

    def test_dtype_device_and_input_contract(self):
        accumulator = StreamingAveragePrecision(
            np.array([1., 2.], np.float32), device='cpu')
        accumulator.update_negative(np.array([0., 1.], np.float32))
        self.assertEqual(accumulator.thresholds.dtype, torch.float32)
        self.assertEqual(accumulator.finalize().dtype, torch.float64)
        self.assertEqual(accumulator.finalize().device.type, 'cpu')
        with self.assertRaises(ValueError):
            accumulator.update_negative(np.array([2., 1.], np.float32), sorted=True)
        with self.assertRaises(ValueError):
            accumulator.update_negative(np.array([float('nan')], np.float32))
        with self.assertRaises(ValueError):
            accumulator.update_negative(np.array([1.], np.float64))

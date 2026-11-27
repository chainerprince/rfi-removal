"""Timing-unit and shape safeguards independent of the external v2 kit."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from cs163_rfi.baseline_runtime import measure, summarize_time, check_mask, array_digest, align_model_input, digest


class Checks(unittest.TestCase):
    def test_synchronized_measurement_and_validation_outside_timer(self):
        seen=[]
        def fn():seen.append('call');return 7
        def sync():seen.append('sync')
        def validate(value):self.assertEqual(value,7);seen.append('validate')
        with patch('cs163_rfi.baseline_runtime.time.perf_counter',side_effect=[0,.001,1,1.002,2,2.003,3,3.004,4,4.005]):
            result,last=measure(fn,synchronize=sync,iterations=5,warmup=2,validate=validate)
        self.assertEqual(last,7);self.assertEqual(result['samples'],5)
        self.assertAlmostEqual(result['median_ms'],3)
        self.assertEqual(seen.count('call'),7);self.assertEqual(seen.count('validate'),7)
        self.assertEqual(seen.count('sync'),11)
    def test_amortization_is_not_single_image_latency(self):
        stats=dict(median_ms=192.)
        r=summarize_time(stats,192)
        self.assertEqual(r['amortized_ms_per_polarized_image'],1.)
        self.assertIn('NOT isolated-image',r['normalization'])
        with self.assertRaises(ValueError):summarize_time(stats,0)
        with self.assertRaises(ValueError):measure(lambda:None,iterations=1,warmup=2)
    def test_alignment_preserves_stored_power_representation(self):
        from cs163_rfi.transfer_evaluation import normalize
        power=np.random.default_rng(4).integers(0,75,(4096,1,384,2),dtype=np.uint8)
        local=normalize(power[:,0,:,0])[0]
        context=normalize(power[:,:,:,0].astype(np.float32).mean(axis=1))[0]
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'input.npy';np.save(file,np.stack([local,context])[None])
            self.assertEqual(align_model_input(power,file,digest(file)),0)
            # Equal native values alone do not guarantee identical normalized floats.
            self.assertTrue(np.array_equal(power,power.astype(np.float32)))
            with self.assertRaisesRegex(ValueError,'does not reproduce'):
                align_model_input(power.astype(np.float32),file,digest(file))

    def test_official_shape_and_byte_digest(self):
        x=np.zeros((96,384,2),bool)
        self.assertIs(check_mask(x),x)
        self.assertEqual(array_digest(x),array_digest(x.copy()))
        with self.assertRaises(ValueError):check_mask(x.astype(np.uint8))
        with self.assertRaises(ValueError):check_mask(x[:1])
        with self.assertRaises(ValueError):array_digest(x[:,::2])


if __name__=='__main__':unittest.main()

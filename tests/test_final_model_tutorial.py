"""Portable preprocessing, frozen deployment rule and tutorial execution."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from cs163_rfi import final_model as final
from cs163_rfi.ai_label_data import normalize_features
from cs163_rfi.capacity_models import CapacitySegmentationModel

ROOT = Path(__file__).resolve().parents[1]


class FinalModelTutorial(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.root = Path(self.temporary.name)
        torch.set_num_threads(1)

    def tearDown(self): self.temporary.cleanup()

    def checkpoint(self):
        torch.manual_seed(163); model = CapacitySegmentationModel(**final.CONFIG)
        path = self.root/'test_model.pt'
        torch.save(dict(config=final.CONFIG, cut_bin=final.CUT_BIN, model=model.state_dict()), path)
        path.with_suffix('.json').write_text(json.dumps(dict(checkpoint_sha256=final.sha256(path),
            source_checkpoint_sha256=final.SOURCE_SHA256)))
        return path, model.eval()

    def test_power_order_independent_normalization_and_no_resizing(self):
        local = np.random.default_rng(2).uniform(0, 30, (2, 8, 12)).astype(np.float32)
        mean = local/2+4
        got, _ = final.prepare_features(local, mean)
        expected, _ = normalize_features(np.concatenate([local, mean]))
        np.testing.assert_array_equal(got, expected)
        changed = local.copy(); changed[1] = 100*changed[1]+10
        other, _ = final.prepare_features(changed, mean)
        np.testing.assert_array_equal(other[[0, 2, 3]], got[[0, 2, 3]])
        with self.assertRaises(ValueError): final.prepare_features(local[:, :7], mean[:, :7])

    def test_packed_decoder_feed_sample_antenna_order_and_all96_mean(self):
        path = self.root/'raw.npy'
        raw = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(301989888,))
        view = raw.reshape(2048, 96, 384, 2, 2)
        view[2, 7, 3, 1, 1] = 0xF2   # time 5, feed A: 2**2 + (-1)**2
        view[2, 8, 3, 1, 1] = 0x34   # another antenna: 4**2 + 3**2
        view[2, 7, 3, 0, 0] = 0x80   # time 4, feed B: (-8)**2
        raw.flush(); del raw, view
        local, mean = final.raw_features(path, 7)
        self.assertEqual(local[1, 5, 3], 5); self.assertEqual(local[0, 4, 3], 64)
        self.assertEqual(float(local.sum()), 69)
        self.assertEqual(mean[1, 5, 3], np.float32(30/96))
        self.assertEqual(mean[0, 4, 3], np.float32(64/96))
        self.assertEqual(np.count_nonzero(mean), 2)

    def test_safe_bundle_strict_load_and_validation_cutoff(self):
        path, original = self.checkpoint(); loaded, _ = final.load_model(path)
        x = np.random.default_rng(4).normal(size=(4, 8, 12)).astype(np.float32)
        logits, prob, mask = final.predict(loaded, x)
        with torch.inference_mode(): expected = original(torch.from_numpy(x)[None])[0].numpy()
        np.testing.assert_array_equal(logits, expected)
        np.testing.assert_array_equal(mask, np.floor(prob.astype(np.float64)*65535) >= 2654)
        self.assertEqual(logits.shape, (2, 8, 12))
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'): final.load_model(path)

    def test_tutorial_runs_and_displays_results_without_env(self):
        path, _ = self.checkpoint(); data = self.root/'power.npz'; output = self.root/'output'
        rng = np.random.default_rng(3); local = rng.uniform(0, 30, (2, 8, 12)).astype(np.float32)
        truth = np.zeros_like(local, bool); truth[0, 2:5, 4:7] = True
        np.savez(data, local_power=local, antenna_mean=np.full_like(local, 8),
                 context_antennas=np.arange(96), truth=truth)
        env = {k: v for k, v in os.environ.items() if not k.startswith('RFI_')}
        env['MPLCONFIGDIR'] = str(self.root/'matplotlib')
        result = subprocess.run([sys.executable, str(ROOT/'tutorials/final_model.py'),
            '--checkpoint', str(path), '--output', str(output), 'predict', '--power', str(data)],
            env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater((output/'prediction.png').stat().st_size, 1000)
        with np.load(output/'prediction.npz') as z:
            self.assertEqual(z['probability'].shape, (2, 8, 12)); self.assertEqual(z['mask'].dtype, bool)
        self.assertEqual(json.loads((output/'prediction.json').read_text())['cut_bin'], 2654)

    def test_binary_ap_is_independently_correct(self):
        spec = importlib.util.spec_from_file_location('tutorial', ROOT/'tutorials/final_model.py')
        tutorial = importlib.util.module_from_spec(spec); spec.loader.exec_module(tutorial)
        counts = [2264414, 2525919, 1449033, 201378682]
        m = tutorial.metrics(counts)
        reference = average_precision_score([1, 0, 1, 0], [1, 1, 0, 0], sample_weight=counts)
        self.assertAlmostEqual(m['binary_mask_pixel_ap'], reference, places=14)
        self.assertAlmostEqual(m['f1'], .5325664586807278, places=14)


if __name__ == '__main__': unittest.main()

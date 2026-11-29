"""Architecture parity, normalization freezing and continuation invariants."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from cs163_rfi import run_rfi_levels_experiment as levels
from cs163_rfi.context_models import ContextSegmentationModel


class LevelsChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reference_weight_and_output_parity(self):
        for channels in (1, 2):
            for skips in (False, True):
                torch.manual_seed(163)
                reference = ContextSegmentationModel(use_skips=skips, base=8,
                                                     in_channels=channels, out_channels=1)
                candidate = levels.EncoderDecoderLevelsCNN(levels=2, base_channels=8,
                                        use_skips=skips, input_channels=channels)
                candidate.load_global_two_level(reference.state_dict())
                x = torch.randn(1, channels, 32, 64)
                torch.testing.assert_close(candidate(x), reference(x), rtol=0, atol=0)

    def fixture(self, root):
        rows = []
        for i, split in enumerate(('train', 'train', 'validation')):
            rng = np.random.default_rng(i)
            p = rng.lognormal(size=(32,32)).astype('float32')
            y = p > 1.5
            for name, a in [('power', p), ('mask', y), ('ignore', np.zeros_like(y))]:
                np.save(root/f'{name}{i}.npy', a)
            rows.append(dict(sample_id=str(i), split=split, family='fixture',
                        background_id=str(i), use_antenna_mean=False,
                        power_path=str(root/f'power{i}.npy'),mask_path=str(root/f'mask{i}.npy'),
                        ignore_path=str(root/f'ignore{i}.npy')))
        return pd.DataFrame(rows)

    def test_cached_robust_statistics_and_mutation_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = self.fixture(Path(tmp))
            norm = levels.normalization_config(frame, 'per-image-robust')
            cached = levels.cache_feature_statistics(frame, norm)
            torch.testing.assert_close(levels.Images(frame,norm)[0][0], levels.Images(cached,norm)[0][0],rtol=0,atol=0)
            np.save(frame.iloc[0].power_path,np.zeros((32,32),dtype='float32'))
            with self.assertRaisesRegex(ValueError, 'Input changed'):
                levels.Images(cached,norm)[0]

    def test_resume_matches_uninterrupted_optimizer_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); frame = self.fixture(root)
            norm = dict(mean=[0.],std=[1.]); arm = levels.model_arms(2,False)[0]
            config = dict(calibration_population='fixture')
            fresh=root/'fresh'; resumed=root/'resumed'; fresh.mkdir();resumed.mkdir()
            kwargs = dict(frame=frame,arms=[arm],seed=163,norm=norm,config=config,
                          device=torch.device('cpu'),min_epochs=3,patience=10)
            # Plot generation is irrelevant to the optimizer trajectory invariant.
            real = levels.evaluate
            def evaluate(*args, **kwargs):
                if len(args)>5:
                    args=list(args);args[5]=None
                return real(*args,**kwargs)
            with patch.object(levels,'evaluate',evaluate):
                levels.train_models(out=fresh,epochs=2,**kwargs)
                levels.train_models(out=resumed,epochs=1,**kwargs)
                levels.train_models(out=resumed,epochs=2,resume=True,**kwargs)
            name=f"{arm['name']}_seed163"
            a=torch.load(fresh/name/'last.pt',weights_only=False)
            b=torch.load(resumed/name/'last.pt',weights_only=False)
            self.assertEqual(a['history'],b['history'])
            for key in a['model']:
                torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)

    def test_plateau_resume_preserves_actual_epoch_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); frame = self.fixture(root)
            out = root/'training'; out.mkdir()
            arm = levels.model_arms(2, False)[0]
            kwargs = dict(frame=frame, out=out, arms=[arm], seed=163,
                          norm=dict(mean=[0.], std=[1.]),
                          config=dict(calibration_population='fixture'),
                          device=torch.device('cpu'), epochs=5,
                          min_epochs=1, patience=1, min_delta=1e9)
            first = levels.train_models(**kwargs)
            self.assertEqual(int(first.iloc[0].epochs_run), 2)
            self.assertTrue(bool(first.iloc[0].plateau_reached))
            trial = out/f"{arm['name']}_seed163"
            before = torch.load(trial/'last.pt', weights_only=False)
            resumed = levels.train_models(resume=True, **kwargs)
            after = torch.load(trial/'last.pt', weights_only=False)
            self.assertEqual(int(resumed.iloc[0].epochs_run), before['epoch'])
            self.assertEqual(after['history'], before['history'])
            self.assertEqual(len(pd.read_csv(trial/'history.csv')), before['epoch'])
            for key in before['model']:
                torch.testing.assert_close(after['model'][key], before['model'][key],
                                           rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

"""Architecture parity, normalization freezing and continuation invariants."""
import json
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

    def native96_fixture(self, root):
        folder = root/'recording'; folder.mkdir()
        raw = np.broadcast_to(np.arange(96, dtype=np.uint8)[None,:,None,None],
                              (8,96,16,2)).copy()
        raw[:,7,:,:] = 255
        raw[:,53,:,:] = 255
        np.save(folder/'power.npy', raw)
        masks = np.zeros_like(raw, dtype=bool)
        np.save(folder/'rfi_mask.npy', np.packbits(masks, axis=2))
        masks[:,[7,53],:,:] = True
        np.save(folder/'ignore_mask.npy', np.packbits(masks, axis=2))
        metadata = dict(version='2.0', background=dict(id='block',event='event',split='train'),
                        generator=dict(split='train'),events=[],label_noise_fraction=.01,
                        shape=list(raw.shape),antenna_index=np.roll(np.arange(96),17).tolist(),
                        bad_antennas=[7,53],subband=0)
        (folder/'recording.json').write_text(json.dumps(metadata))
        pd.DataFrame([dict(sample_id=0,path='recording',split='train',rfi_type='carrier')]).to_csv(
            root/'dataset.csv',index=False)
        return folder, raw, metadata

    def test_full96_context_independent_of_target_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, raw, metadata = self.native96_fixture(root)
            frame = levels.native_index(root, pol=0, antennas=[2,91])
            self.assertEqual(frame.antenna.tolist(), [2,91])
            self.assertEqual(frame.station_index.tolist(),
                             [metadata['antenna_index'][i] for i in [2,91]])
            good = [i for i in range(96) if i not in metadata['bad_antennas']]
            expected = raw[:,:,:,0][:,good,:].astype(np.float32).mean(axis=1)
            for row in frame.itertuples():
                np.testing.assert_array_equal(levels.antenna_mean_power(row), expected)
            self.assertFalse(np.array_equal(expected, raw[:,:,:,0][:,[2,91],:].mean(axis=1)))
            self.assertFalse(np.array_equal(expected, raw[:,:,:,0].mean(axis=1)))
            all_targets = levels.native_index(root)
            self.assertEqual(len(all_targets), 94)
            self.assertFalse(set([7,53]) & set(all_targets.antenna))

    def test_native_antenna_metadata_rejects_ambiguous_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, _, metadata = self.native96_fixture(root)
            for station_ids in [[0]*96, list(range(95))+[96], list(range(95))+[True]]:
                invalid = dict(metadata, antenna_index=station_ids)
                (folder/'recording.json').write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, 'physical IDs'):
                    levels.native_index(root)
            for bad in [[7,7], [7.0], [True], [96]]:
                (folder/'recording.json').write_text(json.dumps(dict(metadata,bad_antennas=bad)))
                with self.assertRaisesRegex(ValueError, 'Bad antenna'):
                    levels.native_index(root)

    def test_verified_native_context_cache_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, raw, metadata = self.native96_fixture(root)
            frame = levels.native_index(root, antennas=[2,91])
            expected = levels.antenna_mean_power(next(frame.itertuples())).copy()
            path = root/'context.npy'; np.save(path, expected)
            frame['use_antenna_mean'] = True
            frame['native_context_path'] = str(path)
            frame['native_context_pol'] = 0
            frame['native_context_sha256'] = levels.file_hash(path)
            frame['native_context_power_sha256'] = levels.file_hash(folder/'power.npy')
            frame['native_context_metadata_sha256'] = levels.file_hash(folder/'recording.json')
            row = next(frame.itertuples())
            np.testing.assert_array_equal(levels.antenna_mean_power(row), expected)
            wrong_feed = frame.copy(); wrong_feed['pol'] = 1
            with self.assertRaisesRegex(ValueError, 'polarization'):
                levels.antenna_mean_power(next(wrong_feed.itertuples()))
            signature = levels.feature_source_signature(row)
            np.save(path, expected+1)
            self.assertNotEqual(levels.feature_source_signature(row), signature)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                levels.antenna_mean_power(row)
            np.save(path, expected)
            (folder/'recording.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                levels.antenna_mean_power(row)
            (folder/'recording.json').write_text(json.dumps(metadata))
            np.save(folder/'power.npy', raw+1)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                levels.antenna_mean_power(row)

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

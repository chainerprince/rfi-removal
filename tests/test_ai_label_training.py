"""Resume correctness, test isolation and valid-pixel metrics for the AI-label grid."""
import json
import importlib.util
from types import SimpleNamespace
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('RFI_NAME', 'ai-grid-test')
os.environ.setdefault('RFI_DATA_DIR', '/private/tmp/unused-ai-data')
os.environ.setdefault('RFI_CHECKPOINTS_ROOT', '/private/tmp/unused-ai-checkpoints')
import numpy as np
import torch
from cs163_rfi import ai_label_training as grid


class Checks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.protocol = self.root/'protocol.json'; self.plan = self.root/'plan.json'
        plan = json.loads((Path(grid.__file__).resolve().parents[2]/'configs/ai_label_grid.json').read_text())
        plan['grid'] = dict(use_skips=[False], base=[8], convolutions_per_block=[2])
        plan['screen'].update(epochs_per_candidate=1, retain_candidates=1)
        plan['finalists'].update(max_total_epochs=3, minimum_total_epochs=2, patience=10)
        plan['evaluation']['external_human_frames'] = 1
        self.plan.write_text(json.dumps(plan)); self.rows = []
        for i, split in enumerate(['train', 'validation', 'human_test']):
            x = np.random.default_rng(i).normal(size=(4, 8, 8)).astype(np.float32)
            y = np.zeros((2, 8, 8), bool); y[0, 2:5, 1:7] = True
            valid = np.zeros_like(y); valid[0] = True
            input_file = self.root/f'input{i}.npy'; mask = self.root/f'mask{i}.npz'
            np.save(input_file, x)
            np.savez(mask, target=np.packbits(y, axis=-1), valid=np.packbits(valid, axis=-1))
            self.rows.append(dict(key=f'item{i}', group=f'source{i}', split=split,
                                  input=input_file.name, mask=mask.name,
                                  input_sha256=grid.sha256(input_file), mask_sha256=grid.sha256(mask)))
        self.protocol.write_text(json.dumps(dict(passed=True, records=self.rows)))
        self.run = self.root/'reports'; self.checkpoints = self.root/'weights'
        torch.set_num_threads(1)

    def tearDown(self): self.temp.cleanup()

    def train(self, phase='screen'):
        return grid.train_candidate(self.protocol, self.plan, self.run, self.checkpoints,
                                    'cnn_b8_d2', phase=phase, device='cpu', workers=0, shape=(8, 8))

    def test_screen_cannot_read_human_and_final_preserves_optimizer_history(self):
        human_path = self.root/self.rows[2]['input']; original = human_path.read_bytes(); human_path.unlink()
        first = self.train(); self.assertEqual(first['updates'], 1)
        self.assertEqual(first['epochs'], 1); self.assertIn('positive_bce', first['train'])
        self.assertEqual(first['validation']['positive_pixels'], 18)
        with self.assertRaisesRegex(ValueError, 'frozen final selection'):
            grid.CachedImages(self.protocol, 'human_test', shape=(8, 8))
        with self.assertRaises(FileNotFoundError): self.train('final')
        selection = grid.freeze_selection(self.protocol, self.plan, self.run, self.checkpoints)
        self.assertFalse(selection['test_used_for_selection'])
        first_state = torch.load(self.checkpoints/'cnn_b8_d2/last.pt', weights_only=False)
        final = self.train('final'); self.assertEqual(final['updates'], 3)
        last = torch.load(self.checkpoints/'cnn_b8_d2/last.pt', weights_only=False)
        self.assertEqual(last['history'][0], first_state['history'][0])
        self.assertEqual(len(last['history']), 3)
        self.assertEqual({int(v['step']) for v in last['optimizer']['state'].values()}, {3})
        self.assertNotEqual(first_state['model']['output.bias'].tolist(), last['model']['output.bias'].tolist())
        with self.assertRaisesRegex(ValueError, 'rerun screening'): self.train('screen')
        human_path.write_bytes(original)
        grid.freeze_selection(self.protocol, self.plan, self.run, self.checkpoints, phase='final')
        measured = grid.final_test(self.protocol, self.plan, self.run, self.checkpoints,
                                   device='cpu', workers=0, shape=(8, 8))
        self.assertEqual(measured['human_frames'], 1)
        self.assertEqual(measured['pooled']['positive_pixels'], 18)
        with patch.object(grid, 'evaluate', side_effect=AssertionError('Must reuse frozen evaluation')):
            self.assertEqual(grid.final_test(self.protocol, self.plan, self.run, self.checkpoints,
                                            device='cpu', workers=0, shape=(8, 8)), measured)

    def test_corruption_group_leakage_and_changed_resume_identity_fail(self):
        x = self.root/self.rows[0]['input']; original = x.read_bytes(); x.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'): grid.CachedImages(self.protocol, 'train', shape=(8, 8))
        x.write_bytes(original)
        self.rows[1]['group'] = self.rows[0]['group']
        self.protocol.write_text(json.dumps(dict(passed=True, records=self.rows)))
        with self.assertRaisesRegex(ValueError, 'source-group leakage'): self.train()
        self.rows[1]['group'] = 'separate'; self.protocol.write_text(json.dumps(dict(passed=True, records=self.rows)))
        self.train()
        plan = json.loads(self.plan.read_text()); plan['fixed']['learning_rate'] = .01; self.plan.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'Checkpoint data, plan'): self.train()

    def test_pilot_uses_positive_training_frame_and_decreases_loss(self):
        clean_mask = self.root/'clean.npz'
        empty = np.zeros((2, 8, 8), bool); valid = empty.copy(); valid[0] = True
        np.savez(clean_mask, target=np.packbits(empty, axis=-1), valid=np.packbits(valid, axis=-1))
        clean = dict(self.rows[0], key='clean', positive_pixels=0, mask=clean_mask.name,
                     mask_sha256=grid.sha256(clean_mask))
        self.rows[0]['positive_pixels'] = 18
        self.protocol.write_text(json.dumps(dict(passed=True, records=[clean, *self.rows])))
        report = grid.pilot(self.protocol, self.plan, self.run, device='cpu', shape=(8, 8), overfit_steps=3)
        self.assertTrue(report['passed'])
        self.assertEqual(report['candidates'][0]['pilot_key'], 'item0')
        self.assertEqual(report['candidates'][0]['positive_pixels'], 18)
        self.assertLess(report['candidates'][0]['last_loss'], report['candidates'][0]['first_loss'])

    def test_monitor_uses_authoritative_scheduler_state_without_duplicate_submission(self):
        file = Path(grid.__file__).resolve().parents[2]/'scripts/ai_label_grid.py'
        spec = importlib.util.spec_from_file_location('test_ai_controller', file)
        controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)
        response = lambda text, code=0: SimpleNamespace(stdout=text, returncode=code)
        with patch.object(controller.subprocess, 'run', return_value=response('123_0|RUNNING')) as call:
            self.assertFalse(controller.job_state('123')['terminal']); self.assertEqual(call.call_count, 1)
        with patch.object(controller.subprocess, 'run', side_effect=[response(''), response('')]):
            observation = controller.job_state('123')
            self.assertFalse(observation['terminal']); self.assertEqual(observation['observation'], 'awaiting_accounting')
        with patch.object(controller.subprocess, 'run', side_effect=[response(''), response('123_0|COMPLETED|0:0|\n123_1|COMPLETED|0:0|')]):
            self.assertTrue(controller.job_state('123')['successful'])
        with patch.object(controller.subprocess, 'run', side_effect=[response(''), response('123_0|FAILED|1:0|')]):
            self.assertFalse(controller.job_state('123')['successful'])
        # Recover a submission that reached Slurm before its local state was persisted.
        args = SimpleNamespace(run=self.run)
        aliases = ''.join(f'123_{index}|\n' for index in range(8))
        with patch.object(controller.subprocess, 'run',
                          side_effect=[response(aliases), response('123_[4-7%2]\n')]) as calls:
            self.assertEqual(controller.submit(args, 'train', phase='screen', names=list('abcdefgh')), '123')
            self.assertEqual(calls.call_count, 2)
            self.assertIn('--format=JobID', calls.call_args_list[0].args[0])
            self.assertNotIn('--format=JobIDRaw', calls.call_args_list[0].args[0])
        with patch.object(controller.subprocess, 'run',
                          side_effect=[response('123_0|\n456_0|'), response('')]):
            with self.assertRaisesRegex(ValueError, 'Multiple matching Slurm jobs'):
                controller.submit(args, 'train', phase='screen', names=['a', 'b'])
        self.run.mkdir()
        args = SimpleNamespace(run=self.run, protocol=self.protocol, plan=self.plan,
                               checkpoints=self.checkpoints, repo=file.parents[1], python=Path(sys.executable),
                               gpu='test_gpu', account='test_account', partition='test_partition', workers=0,
                               parallel=2)
        for phase, walltime in [('screen', '00:45:00'), ('final', '03:00:00')]:
            with self.subTest(phase=phase), patch.object(controller.subprocess, 'run',
                    side_effect=[response(''), response(''), response('456')]) as calls:
                self.assertEqual(controller.submit(args, 'train', phase=phase, names=['cnn_b8_d2']), '456')
                command = calls.call_args.args[0]
                self.assertEqual(command[command.index('--time')+1], walltime)

    def test_monitor_restart_reuses_frozen_screen_after_final_weights_change(self):
        file = Path(grid.__file__).resolve().parents[2]/'scripts/ai_label_grid.py'
        spec = importlib.util.spec_from_file_location('test_ai_restart', file)
        controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)
        self.run.mkdir(); self.checkpoints.mkdir()
        bound = grid.identity(self.protocol, self.plan)
        candidate = 'cnn_b8_d2'; folder = self.run/candidate; folder.mkdir()
        weights = self.checkpoints/candidate; weights.mkdir()
        checkpoint = weights/'best.pt'; checkpoint.write_bytes(b'screen weights')
        row = dict(identity=bound, phase='screen', candidate=candidate, epochs=1,
                   validation=dict(pixel_ap=.2), checkpoint_sha256=grid.sha256(checkpoint), best_epoch=1)
        grid.write_json(folder/'screen_result.json', row)
        grid.freeze_selection(self.protocol, self.plan, self.run, self.checkpoints)
        # Final continuation legitimately replaces the same best.pt path.
        checkpoint.write_bytes(b'improved finalist weights')
        grid.write_json(folder/'final_result.json', dict(row, phase='final', epochs=3,
                        validation=dict(pixel_ap=.3), checkpoint_sha256=grid.sha256(checkpoint), best_epoch=3))
        grid.freeze_selection(self.protocol, self.plan, self.run, self.checkpoints, phase='final')
        grid.write_json(self.run/'pilot.json', dict(passed=True, identity=bound))
        grid.write_json(self.run/'human_test_result.json', dict(identity=bound))
        args = SimpleNamespace(action='monitor', protocol=self.protocol, plan=self.plan, run=self.run,
                               checkpoints=self.checkpoints, repo=file.parents[1], python=Path(sys.executable),
                               gpu='test_gpu', account='test_account', partition='test_partition', workers=0)
        controller_bound = dict(**bound, controller_sha256=grid.sha256(file),
                                slurm_sha256=grid.sha256(args.repo/'slurm/ai_label_grid.sh'),
                                submission=dict(gpu=args.gpu, account=args.account, partition=args.partition,
                                                workers=args.workers, python=str(args.python)))
        jobs = dict(pilot='10', screen='11', final='12', human_test='13')
        grid.write_json(self.run/'controller.json', dict(identity=controller_bound, stage='final', jobs=jobs))
        with patch.object(controller, 'submit', side_effect=AssertionError('Duplicate submission')), \
             patch.object(controller, 'wait_job') as wait, \
             patch.object(controller.subprocess, 'run') as plot:
            controller.monitor(args)
            self.assertEqual(wait.call_count, 4)
            self.assertEqual(plot.call_count, 1)
            completed = json.loads((self.run/'controller.json').read_text())
            self.assertEqual(completed['stage'], 'complete'); self.assertEqual(completed['jobs'], jobs)
            # Restarting an already completed controller also submits nothing.
            controller.monitor(args)
            self.assertEqual(wait.call_count, 8)
        # An immediately started monitor must wait before opening pilot.json.
        (self.run/'pilot.json').unlink()
        waited = []
        def complete_pilot(job, *_):
            waited.append(job)
            if job == jobs['pilot']:
                grid.write_json(self.run/'pilot.json', dict(passed=True, identity=bound))
        with patch.object(controller, 'submit', side_effect=AssertionError('Duplicate submission')), \
             patch.object(controller, 'wait_job', side_effect=complete_pilot), \
             patch.object(controller.subprocess, 'run'):
            controller.monitor(args)
        self.assertEqual(waited, list(jobs.values()))
        frozen = json.loads((self.run/'finalists.json').read_text())
        frozen['results'][0]['validation_ap'] = .9
        grid.write_json(self.run/'finalists.json', frozen)
        with self.assertRaisesRegex(ValueError, 'original screening metadata'):
            controller.screen_finalists(args, json.loads(self.plan.read_text()))

    def test_calibration_never_exceeds_cap_and_ignored_pixels_have_no_gradient(self):
        ph = np.zeros(grid.BINS, np.int64); nh = ph.copy()
        ph[200] = 10; nh[100] = 999; nh[300] = 1
        cut = grid.calibrate_fpr(ph, nh)
        self.assertEqual(cut['cut_bin'], 101)
        self.assertLessEqual(cut['validation']['fpr'], .001)
        z = torch.zeros((1, 2, 4, 4), requires_grad=True)
        target = torch.zeros_like(z); valid = torch.zeros_like(z, dtype=torch.bool); valid[:, 0] = True
        grid.valid_loss(z, target, valid).backward()
        self.assertEqual(float(z.grad[:, 1].abs().sum()), 0.)
        self.assertGreater(float(z.grad[:, 0].abs().sum()), 0.)


if __name__ == '__main__': unittest.main()

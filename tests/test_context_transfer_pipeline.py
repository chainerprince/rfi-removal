"""Fail-closed selection and replay provenance for the chained transfer job."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import context_depth_transfer as runner
from cs163_rfi.real_scaling import sha256


class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.private=root/'private/context_depth_v1';self.public=root/'results/context_depth_v1'
        self.private.mkdir(parents=True);self.public.mkdir(parents=True)
        reference=root/'results/publication_v1';reference.mkdir()
        self.write(reference/'transfer_summary.json',dict(cohort=dict(protocol_sha256='new')))
        self.manifest=root/'manifest.csv';self.manifest.write_text('frozen manifest')
        self.checkpoint=root/'best.pt';self.checkpoint.write_bytes(b'checkpoint fixture')
        self.recipe=dict(manifest_sha256=sha256(self.manifest))
        self.write(self.public/'recipe.json',self.recipe)
        self.selected=dict(selected_on='synthetic_validation_only',test_used_for_selection=False,
            recipe_sha256=sha256(self.public/'recipe.json'),checkpoint=str(self.checkpoint),
            checkpoint_sha256=sha256(self.checkpoint),selected_depth=2)
        self.write(self.private/'selection.json',self.selected)
        self.addCleanup(patch.stopall)
        patch.multiple(runner.paths,CHECKPOINT_DIR=root/'private',RESULTS_DIR=root/'results',REPO_ROOT=root).start()
        patch('sys.argv',['transfer','--manifest',str(self.manifest),'--real-data',str(root/'human'),'--raw-root',str(root/'raw')]).start()
        self.run=patch.object(runner.subprocess,'run').start()
    def write(self,p,v):p.write_text(json.dumps(v))
    def test_reject_test_selected_model_before_launch(self):
        self.selected['test_used_for_selection']=True;self.write(self.private/'selection.json',self.selected)
        with self.assertRaisesRegex(ValueError,'Selection must be frozen'):runner.main()
        self.run.assert_not_called()
    def test_reject_manifest_not_used_for_training(self):
        self.manifest.write_text('different manifest')
        with self.assertRaisesRegex(ValueError,'manifest differs'):runner.main()
        self.run.assert_not_called()
    def test_reject_stale_human_snapshot_on_replay(self):
        output=self.private/'selected_transfer_axes_v2';output.mkdir()
        preflight=dict(checkpoint=dict(sha256=sha256(self.checkpoint)),manifest_sha256=sha256(self.manifest),
            real_snapshot=dict(protocol_sha256='old'))
        self.write(output/'preflight.json',preflight)
        self.write(output/'complete.json',dict(passed=True,preflight_sha256=sha256(output/'preflight.json')))
        with patch.object(runner,'protocol_snapshot',return_value=({},dict(protocol_sha256='new'))):
            with self.assertRaisesRegex(ValueError,'different inputs/weights'):runner.main()
        # Only the local plotting helper ran; no inference replay was launched.
        self.assertEqual(self.run.call_count,1)
    def test_reject_stale_real_adapter_on_replay(self):
        output=self.private/'selected_transfer_axes_v2';output.mkdir()
        preflight=dict(checkpoint=dict(sha256=sha256(self.checkpoint)),manifest_sha256=sha256(self.manifest),
            real_snapshot=dict(protocol_sha256='new'),implementation_sha256={'transfer_evaluation.py':'old-adapter'})
        self.write(output/'preflight.json',preflight)
        self.write(output/'complete.json',dict(passed=True,preflight_sha256=sha256(output/'preflight.json')))
        with patch.object(runner,'protocol_snapshot',return_value=({},dict(protocol_sha256='new'))):
            with self.assertRaisesRegex(ValueError,'stale real-data adapter'):runner.main()
        self.assertEqual(self.run.call_count,1)

    def test_reject_changed_original_human_cohort_before_launch(self):
        with patch.object(runner,'protocol_snapshot',return_value=({},dict(protocol_sha256='edited'))):
            with self.assertRaisesRegex(ValueError,'original frozen 132-frame'):runner.main()
        self.run.assert_not_called()


if __name__=='__main__':unittest.main()

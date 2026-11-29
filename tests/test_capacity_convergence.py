"""Long continuation must distinguish plateau, budget exhaustion and matched controls."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from cs163_rfi import capacity_convergence as module
from cs163_rfi.real_scaling import sha256


class Checks(unittest.TestCase):
    def test_plateau_has_minimum_training_and_distinguishes_cap(self):
        self.assertFalse(module.plateau(19,2))
        self.assertTrue(module.plateau(20,2))
        self.assertFalse(module.plateau(28,19))
        self.assertTrue(module.plateau(29,19))
        self.assertEqual(module.stopping_state(50,49),'continue')
        self.assertEqual(module.stopping_state(100,99),'budget_capped_not_converged')
        self.assertEqual(module.stopping_state(100,80),'validation_plateau')

    def test_import_keeps_model_optimizer_and_original_file_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'last.pt'
            original=dict(fingerprint='historical',architecture='cnn',round=1,
                          model={'w':torch.tensor([1.,2.])},optimizer={'moment':torch.tensor([3.])})
            torch.save(original,f);before=sha256(f)
            imported=module.import_checkpoint(f,'cnn','historical','new-study')
            self.assertEqual(sha256(f),before)
            self.assertEqual(imported['fingerprint'],'new-study')
            self.assertTrue(torch.equal(imported['model']['w'],original['model']['w']))
            self.assertTrue(torch.equal(imported['optimizer']['moment'],original['optimizer']['moment']))
            self.assertEqual(imported['imported_from']['checkpoint_sha256'],before)
            with self.assertRaises(ValueError):module.import_checkpoint(f,'unet','historical','new')
            with self.assertRaises(ValueError):module.import_checkpoint(f,'cnn','wrong','new')

    def test_freeze_rejects_nonconvergence_and_unmatched_controls_without_test_access(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args=type('Args',(),dict(output=root))()
            records=[]
            for a in module.ARCHITECTURES:
                for branch in ('ssl','control'):
                    f=root/a/branch/'result.json';f.parent.mkdir(parents=True)
                    r=dict(fingerprint='fixture',architecture=a,branch=branch,epochs=20,optimizer_updates=2000,
                           stopping_reason='validation_plateau' if branch=='ssl' else 'matched_ssl_budget')
                    f.write_text(json.dumps(r));records.append((f,r))
            with patch.object(module,'recipe',return_value=(dict(fingerprint='fixture'),dict(cache_file_sha256={}),None,None)):
                result=module.freeze(args);self.assertFalse(result['test_used_for_selection'])
                f,r=records[1];r['optimizer_updates']=1999;f.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError,'budget differs'):module.freeze(args)
                r['optimizer_updates']=2000;f.write_text(json.dumps(r))
                f,r=records[0];r['stopping_reason']='budget_capped_not_converged';f.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError,'requires review'):module.freeze(args)


if __name__=='__main__':unittest.main()

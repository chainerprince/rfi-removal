"""Capacity and teacher-policy gates; the original scientific checks also remain mandatory."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
os.environ.setdefault('RFI_NAME','capacity-check')
os.environ.setdefault('RFI_DATA_DIR',str(Path(tempfile.gettempdir())/'unused-rfi-data'))
os.environ.setdefault('RFI_CHECKPOINTS_ROOT',str(Path(tempfile.gettempdir())/'unused-rfi-checkpoints'))
import torch
from cs163_rfi.capacity_models import CapacitySegmentationModel
from cs163_rfi.context_models import ContextSegmentationModel, AxialContext, LogitAxialMix
from cs163_rfi import capacity_pseudo as run
from cs163_rfi.weak_learning import loss_on_valid
torch.set_num_threads(1)

class CapacityChecks(unittest.TestCase):
    def test_original_model_is_exact_special_case(self):
        for skips in [False,True]:
            torch.manual_seed(163);old=ContextSegmentationModel(skips)
            new=CapacitySegmentationModel(skips,base=8,convolutions_per_block=2)
            new.load_state_dict(old.state_dict(),strict=True)
            x=torch.randn(1,4,16,20)
            self.assertTrue(torch.equal(old(x),new(x)))
            old(x).square().mean().backward();new(x).square().mean().backward()
            for p,q in zip(old.parameters(),new.parameters()):self.assertTrue(torch.equal(p.grad,q.grad))

    def test_larger_models_keep_context_and_separate_heads(self):
        for skips in [False,True]:
            model=CapacitySegmentationModel(skips)
            self.assertGreater(sum(p.numel() for p in model.parameters()),200000)
            self.assertEqual(sum(isinstance(m,AxialContext) for m in model.modules()),3)
            self.assertEqual(sum(isinstance(m,LogitAxialMix) for m in model.modules()),1)
            for block in [model.enc1,model.enc2,model.bottleneck,model.dec2,model.dec1]:
                self.assertEqual(sum(isinstance(m,torch.nn.Conv2d) for m in block.modules()),4)
            z=model(torch.randn(1,4,16,20));self.assertEqual(tuple(z.shape),(1,2,16,20))
            valid=torch.zeros_like(z,dtype=torch.bool);valid[:,0]=True
            loss_on_valid(z,torch.zeros_like(z),valid).backward()
            self.assertEqual(float(model.output.weight.grad[1].abs().sum()),0.)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_stage_algorithm_is_unchanged(self):
        root=Path(run.__file__).parent
        def function(name):return next(n for n in ast.parse((root/name).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='train_stage')
        self.assertEqual(ast.dump(function('weak_learning.py')),ast.dump(function('capacity_training.py')))

    def test_teacher_parent_changes_follow_requested_policy(self):
        for policy in ['best_teacher','latest_student']:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);(root/'preflight.json').write_text(json.dumps(dict(passed=True,fingerprint='fixture',gpu='fixture',torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())))
                (root/'protocol_private.json').write_text(json.dumps(dict(rounds=2,add_per_round=100)))
                cfg=dict(run.DEFAULTS,teacher_policy=policy,max_rounds=2);parents=[];teachers=[]
                def stage(**kw):parents.append((kw['branch'],kw['round_index'],str(kw.get('parent'))))
                def record(output,checkpoints,a,branch,rnd):
                    return dict(architecture=a,branch=branch,round=rnd,relative=f'{a}/{branch}/round_{rnd:02d}',checkpoint_sha256=f'{a}-{branch}-{rnd}',validation_ap=[.8,.4,.6][rnd])
                def pseudo(data,output,checkpoints,protocol,current,rnd,frozen,device):
                    teachers.append({a:r['round'] for a,r in current.items()});return dict(training_enabled=True)
                with patch.object(run,'setup_torch'),patch.object(run.torch.cuda,'is_available',return_value=True),patch.object(run.torch.cuda,'get_device_name',return_value='fixture'),patch.object(run,'recipe',return_value=dict(fingerprint='fixture',config=cfg)),patch.object(run,'assert_isolation'),patch.object(run,'HumanDataset'),patch.object(run,'PseudoDataset'),patch.object(run,'train_stage',side_effect=stage),patch.object(run,'record_stage',side_effect=record),patch.object(run,'make_pseudo',side_effect=pseudo):
                    selection=run.train(root,root,root,root/'unused')
                self.assertEqual(teachers[0],dict(cnn=0,unet=0))
                self.assertEqual(teachers[1],dict(cnn=0,unet=0) if policy=='best_teacher' else dict(cnn=1,unet=1))
                self.assertTrue(all(r['round']==(0 if policy=='best_teacher' else 2) for r in selection['teachers'].values()))
                for branch,rnd,parent in parents:
                    if rnd==2:self.assertIn('round_00' if policy=='best_teacher' else 'round_01',parent)

    def test_saved_test_results_complete_metadata_without_reinference(self):
        from cs163_rfi.real_scaling import sha256
        for policy in ['best_teacher','latest_student']:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);relative='cnn/baseline/round_00';stage=root/relative;stage.mkdir(parents=True)
                checkpoint=stage/'best.pt';checkpoint.write_bytes(b'opaque fixture; must not load model')
                record=dict(architecture='cnn',branch='baseline',round=0,relative=relative,checkpoint_sha256=sha256(checkpoint),validation_ap=.4)
                selection=dict(fingerprint='fixture',test_used_for_selection=False,records=[record])
                (root/'selection_frozen.json').write_text(json.dumps(selection));(root/'protocol_private.json').write_text('{}')
                measured=dict(fingerprint='fixture',checkpoint_sha256=sha256(checkpoint),selection_sha256=sha256(root/'selection_frozen.json'),pooled=dict(ap=.3,precision=.2,recall=.4,f1=.26,fpr=.01))
                (stage/'test_result.json').write_text(json.dumps(measured))
                frozen=dict(fingerprint='fixture',config=dict(teacher_policy=policy))
                class TestData:
                    items=[dict(labels=[{}])]
                    def __len__(self):return 1
                with patch.object(run,'setup_torch'),patch.object(run,'recipe',return_value=frozen),patch.object(run,'assert_isolation'),patch.object(run,'HumanDataset',return_value=TestData()),patch.object(run,'make_loader'),patch.object(run,'stage_result',return_value=dict(best_epoch=2,pseudo_enabled=False)),patch.object(run,'load_model',side_effect=AssertionError('Unexpected inference')):
                    rows=run.final_evaluation(root,root,root,root/'unused')
                completion=json.loads((root/'evaluation_complete.json').read_text())
                self.assertTrue(completion['passed']);self.assertEqual(completion['teacher_policy'],policy)
                self.assertEqual(rows[0]['pixel_ap_box_proxy'],.3)

if __name__=='__main__':unittest.main(verbosity=2)

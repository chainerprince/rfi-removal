import copy
import unittest
import numpy as np
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.utils.data import Dataset
from cs163_rfi import capacity_continued as module
from cs163_rfi.capacity_continued import expanded_candidates,outer_stop,OUTER
from cs163_rfi.weak_data import pair_key


class Checks(unittest.TestCase):
    def test_round_patience_allows_recovery_before_minimum(self):
        self.assertFalse(outer_stop(3,3))
        self.assertTrue(outer_stop(4,3))
        self.assertFalse(outer_stop(5,0))
        self.assertEqual(OUTER['max_rounds'],8)

    def test_expansion_preserves_seeded_prefix_and_source_exclusion(self):
        rows=[dict(id=f'b{i:02}',utc=f'2026-10-{i+1:02}T00:00:00',event=f'e{i}') for i in range(12)]
        human=[dict(group='2026-10-01',event='e0',split='val'),dict(group='2026-10-02',event='e1',split='test')]
        reserved={pair_key('b02',0)}
        pool=[dict(key=pair_key(r['id'],a),block=r['id'],antenna=a,group=r['utc'][:10],event=r['event'],split='train') for r in rows[2:] for a in range(96) if pair_key(r['id'],a) not in reserved]
        order=np.random.default_rng(164).permutation(len(pool))[:300]
        p=dict(human=human,reserved_human_pairs=sorted(reserved),candidates=[pool[i] for i in order])
        result=expanded_candidates(p,rows)
        self.assertEqual(result[:300],p['candidates']);self.assertEqual(len(result),800)
        self.assertFalse({x['event'] for x in result}&{'e0','e1'})
        bad=copy.deepcopy(p);bad['candidates'][0]['antenna']=999
        with self.assertRaisesRegex(ValueError,'prefix changed'):expanded_candidates(bad,rows)

    def test_tiny_cpu_training_matches_control_and_resumes_exact_checkpoint(self):
        class Tiny(Dataset):
            def __len__(self):return 3
            def __getitem__(self,index):
                x=torch.full((4,4,4),float(index)/3)
                y=torch.zeros((2,4,4));y[:,1:3,1:3]=1
                return x,y,torch.ones_like(y,dtype=torch.bool)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);args=SimpleNamespace(output=root/'reports',checkpoints=root/'weights',expanded_data=root,workers=0,pseudo_enabled=True)
            model=torch.nn.Conv2d(4,2,1);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
            parent=root/'parent.pt';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),fingerprint='fixture',architecture='cnn'),parent)
            cpu=torch.device('cpu')
            rules=dict(minimum_epochs=2,initial_cap=3,extended_cap=4,patience=1,significant_ap_delta=2.)
            with patch.object(module,'HumanDataset',side_effect=lambda *a:Tiny()),patch.object(module,'build_model',side_effect=lambda *a:torch.nn.Conv2d(4,2,1)),patch.object(module.torch,'device',return_value=cpu),patch.dict(module.RULE,rules):
                first=module.train_stage(args,dict(fingerprint='fixture'),{},'cnn','ssl',2,parent,Tiny())
                control=module.train_stage(args,dict(fingerprint='fixture'),{},'cnn','control',2,parent,Tiny(),matched_epochs=first['epochs'])
                self.assertEqual(first['optimizer_updates'],control['optimizer_updates'])
                self.assertEqual(first['epochs'],2);self.assertEqual(first['optimizer_updates'],6)
                # Simulate interruption after a finished last checkpoint but before result serialization.
                result=args.output/'cnn/ssl/round_02/result.json';result.unlink()
                resumed=module.train_stage(args,dict(fingerprint='fixture'),{},'cnn','ssl',2,parent,Tiny())
                self.assertEqual(resumed['checkpoint_sha256'],first['checkpoint_sha256'])
                self.assertEqual(resumed['optimizer_updates'],first['optimizer_updates'])
                interrupted_args=SimpleNamespace(**vars(args));interrupted_args.output=root/'interrupted-reports';interrupted_args.checkpoints=root/'interrupted-weights'
                save=module.atomic_checkpoint
                def interrupt_after_first_last(file,state):
                    save(file,state)
                    if file.name=='last.pt' and state['epoch']==1:raise RuntimeError('simulated interruption')
                with patch.object(module,'atomic_checkpoint',side_effect=interrupt_after_first_last):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                        module.train_stage(interrupted_args,dict(fingerprint='fixture'),{},'cnn','ssl',2,parent,Tiny())
                restored=module.train_stage(interrupted_args,dict(fingerprint='fixture'),{},'cnn','ssl',2,parent,Tiny())
                from cs163_rfi.capacity_convergence import nested_equal
                for name in ('last.pt','best.pt'):
                    uninterrupted=torch.load(args.checkpoints/'cnn/ssl/round_02'/name,weights_only=False)
                    interrupted=torch.load(interrupted_args.checkpoints/'cnn/ssl/round_02'/name,weights_only=False)
                    self.assertTrue(nested_equal(uninterrupted['model'],interrupted['model']))
                    self.assertTrue(nested_equal(uninterrupted['optimizer'],interrupted['optimizer']))
                self.assertEqual(restored['optimizer_updates'],first['optimizer_updates'])


    def test_controller_policy_selection_and_matched_budgets(self):
        for policy in ('best_teacher','latest_student'):
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);args=SimpleNamespace(output=root,checkpoints=root,expanded_data=root,policy=policy)
                frozen=dict(fingerprint='fixture');protocol=dict(cache_file_sha256={});seen=[]
                def record(a,b,r):
                    ap=.5 if r==0 else (.4 if r==1 else {2:.6,3:.55,4:.52,5:.51}[r])
                    return dict(architecture=a,branch=b,round=r,relative=f'{a}/{b}/round_{r:02}',validation_ap=ap,checkpoint_sha256='fixture')
                def train(args,f,p,a,b,r,parent,pseudo,matched_epochs=None):
                    epochs=20+r
                    if b=='control':self.assertEqual(matched_epochs,epochs)
                    return dict(epochs=epochs,optimizer_updates=100*r*epochs,stopping_reason='validation_plateau' if b=='ssl' else 'matched_ssl_budget')
                def pseudo(data,output,weights,protocol,teachers,r,frozen,device):
                    seen.append((r,teachers['cnn']['round']));return dict(training_enabled=True)
                with patch.object(module,'setup'),patch.object(module.torch.cuda,'is_available',return_value=True),patch.object(module.torch.cuda,'get_device_name',return_value='NVIDIA H200'),patch.object(module.torch,'__version__','2.6.0+cu126'),patch.object(module.torch.version,'cuda','12.6'),patch.object(module.torch.backends.cudnn,'version',return_value=90501),patch.object(module,'freeze_recipe',return_value=(frozen,protocol)),patch.object(module,'import_stage',side_effect=lambda args,f,a,b,r:record(a,b,r)),patch.object(module,'record_stage',side_effect=lambda args,a,b,r:record(a,b,r)),patch.object(module,'train_stage',side_effect=train),patch.object(module,'make_pseudo',side_effect=pseudo),patch.object(module,'PseudoDataset',return_value=[]):
                    result=module.run(args)
                self.assertEqual(result['rounds_completed'],5)
                self.assertFalse(result['test_used_for_selection'])
                self.assertEqual(result['teachers']['cnn']['round'],2 if policy=='best_teacher' else 5)
                self.assertEqual(seen[-1][1],2 if policy=='best_teacher' else 4)

    def test_existing_pseudo_manifest_rejects_changed_teachers(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'pseudo/round_02';folder.mkdir(parents=True)
            teachers={a:dict(checkpoint_sha256=a) for a in ('cnn','unet')}
            original=dict(fingerprint='fixture',teachers={a:a for a in teachers},items=[])
            path=folder/'manifest.json';path.write_text(json.dumps(original));before=path.read_bytes()
            result=module.make_pseudo(root,root,root,{},teachers,2,dict(config={},fingerprint='fixture'),torch.device('cpu'))
            self.assertEqual(result,original);self.assertEqual(path.read_bytes(),before)
            teachers['cnn']['checkpoint_sha256']='changed'
            with self.assertRaises(AssertionError):module.make_pseudo(root,root,root,{},teachers,2,dict(config={},fingerprint='fixture'),torch.device('cpu'))
            self.assertEqual(path.read_bytes(),before)

    def test_testset_firewall_precedes_any_dataset_loading(self):
        with patch.object(module,'HumanDataset') as dataset:
            with self.assertRaisesRegex(ValueError,'Both policy selections'):
                module.evaluate_frozen(SimpleNamespace(peer_output=None))
            dataset.assert_not_called()
        with tempfile.TemporaryDirectory() as temp:
            roots=[Path(temp)/'one',Path(temp)/'two']
            for i,root in enumerate(roots):
                root.mkdir();(root/'selection_frozen.json').write_text(json.dumps(dict(passed=True,test_used_for_selection=False,fingerprint=str(i),teacher_policy='best_teacher' if i==0 else 'latest_student')))
                (root/'recipe.json').write_text(json.dumps(dict(fingerprint=str(i),config=dict(teacher_policy='best_teacher' if i==0 else 'latest_student'),data_sha256=str(i))))
            with patch.object(module,'HumanDataset') as dataset:
                with self.assertRaisesRegex(ValueError,'Unrelated policy recipes'):
                    module.evaluate_frozen(SimpleNamespace(output=roots[0],peer_output=roots[1]))
                dataset.assert_not_called()


    def test_authorized_test_loader_explicitly_opts_in(self):
        with tempfile.TemporaryDirectory() as temp:
            roots=[Path(temp)/'one',Path(temp)/'two']
            for i,root in enumerate(roots):
                policy='best_teacher' if i==0 else 'latest_student';root.mkdir()
                records=[]
                for a in ('cnn','unet'):
                    for branch,rounds in [('baseline',[0]),('ssl',range(1,5)),('control',range(1,5))]:
                        for r in rounds:
                            relative=f'{a}/{branch}/round_{r:02}';digest=f'{a}-{branch}-{r}'
                            stage=root/relative;stage.mkdir(parents=True)
                            (stage/'result.json').write_text(json.dumps(dict(fingerprint=str(i),checkpoint_sha256=digest,epochs=20,optimizer_updates=100*r*20)))
                            records.append(dict(architecture=a,branch=branch,round=r,relative=relative,checkpoint_sha256=digest))
                (root/'selection_frozen.json').write_text(json.dumps(dict(passed=True,test_used_for_selection=False,fingerprint=str(i),teacher_policy=policy,records=records,rounds_completed=4,stop_reason='validation_plateau',trajectory=[dict(round=r,consecutive_nonimproving_rounds=3) for r in range(1,5)])))
                (root/'recipe.json').write_text(json.dumps(dict(fingerprint=str(i),config=dict(teacher_policy=policy),data_sha256='same')))
            args=SimpleNamespace(output=roots[0],peer_output=roots[1],expanded_data=Path(temp))
            with patch.object(module,'HumanDataset',return_value=[]) as dataset,patch.object(module,'setup'),patch.object(module,'freeze_recipe',return_value=(dict(fingerprint='0'),dict(cache_file_sha256={}))),patch.object(module.torch.cuda,'is_available',return_value=True),patch.object(module.torch.cuda,'get_device_name',return_value='NVIDIA H200'),patch.object(module.torch,'__version__','2.6.0+cu126'),patch.object(module.torch.version,'cuda','12.6'),patch.object(module.torch.backends.cudnn,'version',return_value=90501):
                with self.assertRaisesRegex(ValueError,'unchanged 33'):
                    module.evaluate_frozen(args)
                dataset.assert_called_once_with(Path(temp),dict(cache_file_sha256={}),'test',allow_test=True)
            bad=json.loads((roots[0]/'selection_frozen.json').read_text());bad.update(rounds_completed=0,records=[])
            (roots[0]/'selection_frozen.json').write_text(json.dumps(bad))
            with patch.object(module,'HumanDataset') as dataset:
                with self.assertRaisesRegex(ValueError,'Incomplete outer study'):
                    module.evaluate_frozen(args)
                dataset.assert_not_called()

    def test_cross_policy_pseudo_reuse_fails_early_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'pseudo/round_02';folder.mkdir(parents=True)
            file=folder/'manifest.json';file.write_text(json.dumps(dict(fingerprint='best-policy')));before=file.read_bytes()
            module.check_pseudo_owner(root,'best-policy')
            with self.assertRaisesRegex(ValueError,'separate data views'):
                module.check_pseudo_owner(root,'latest-policy')
            self.assertEqual(file.read_bytes(),before)


if __name__=='__main__':unittest.main()

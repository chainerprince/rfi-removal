"""Scientific preflight checks for axial context, box geometry, isolation and pseudo masks."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('RFI_NAME','scientific-check')
os.environ.setdefault('RFI_DATA_DIR',str(Path(tempfile.gettempdir())/'unused-rfi-data'))
os.environ.setdefault('RFI_CHECKPOINTS_ROOT',str(Path(tempfile.gettempdir())/'unused-rfi-checkpoints'))
import numpy as np
import torch
from cs163_rfi.context_models import AxialContext, ContextSegmentationModel, LogitAxialMix
from cs163_rfi.real_scaling import BINS
from cs163_rfi.weak_data import HumanDataset, antenna_mean, assert_isolation, fit_normalization, group_split, local_power, pack_masks, rasterize
from cs163_rfi.weak_learning import calibration, consensus, loss_on_valid

torch.set_num_threads(1)


def reference_model(path):
    notebook=json.loads(Path(path).read_text())
    source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'class SegmentationCNN' in ''.join(c['source']))
    tree=ast.parse(source);names={'DoubleConv','AxialContext','LogitAxialMix','SegmentationCNN'}
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    assert {n.name for n in tree.body}==names
    scope={'torch':torch,'nn':torch.nn};exec(compile(tree,'supplied_architecture_reference','exec'),scope)
    return scope['SegmentationCNN'](in_channels=2,base=8,use_axial_context=True)


class WeakLearningChecks(unittest.TestCase):
    def test_supplied_reference_exact_forward_and_gradient_parity(self):
        path=os.environ.get('RFI_MODEL_REFERENCE')
        if not path:self.skipTest('Set RFI_MODEL_REFERENCE; mandatory in the HPC preflight.')
        torch.manual_seed(163);reference=reference_model(path)
        actual=ContextSegmentationModel(False,8,2,1);actual.load_state_dict(reference.state_dict(),strict=True)
        x=torch.randn(2,2,32,40);target=torch.rand(2,1,32,40)
        left,right=reference(x),actual(x);self.assertTrue(torch.equal(left,right))
        torch.nn.functional.binary_cross_entropy_with_logits(left,target).backward()
        torch.nn.functional.binary_cross_entropy_with_logits(right,target).backward()
        for (a,p),(b,q) in zip(reference.named_parameters(),actual.named_parameters()):
            self.assertEqual(a,b);self.assertTrue(torch.equal(p.grad,q.grad),a)

    def test_axial_averages_preserve_the_correct_axis(self):
        x=torch.arange(1.,13.).reshape(1,1,3,4);layer=AxialContext(1)
        with torch.no_grad():layer.mix[0].weight.zero_();layer.mix[0].bias.zero_();layer.mix[0].weight[0,1,0,0]=1
        self.assertTrue(torch.equal(layer(x),x+x.mean(2,keepdim=True)))
        mix=LogitAxialMix();expected=(x+x.mean(2,keepdim=True)+x.mean(3,keepdim=True))/3
        self.assertTrue(torch.allclose(mix(x),expected))

    def test_two_heads_and_partial_feed_gradients(self):
        for skips,parameters in [(False,30757),(True,33637)]:
            torch.manual_seed(163);model=ContextSegmentationModel(skips)
            x=torch.randn(1,4,32,40);z=model(x)
            self.assertEqual(tuple(z.shape),(1,2,32,40));self.assertEqual(sum(p.numel() for p in model.parameters()),parameters)
            y=torch.zeros_like(z);y[:,0,8:16,10:20]=1
            valid=torch.zeros_like(y,dtype=torch.bool);valid[:,0]=True
            loss_on_valid(z,y,valid).backward()
            self.assertEqual(float(model.output.weight.grad[1].abs().sum()),0.)
            self.assertEqual(float(model.output.bias.grad[1].abs().sum()),0.)
            self.assertIsNotNone(model.logit_mix.weight_logits.grad)
            self.assertGreater(float(model.logit_mix.weight_logits.grad.abs().sum()),0.)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_native_byte_order_and_all_96_antenna_mean(self):
        view=np.empty((4,96,3,2,2),np.uint8)
        for a in range(96):view[:,a]=a%8
        view[1,3,2,1,1]=0x8f
        expected=np.empty((8,96,3,2),np.uint8)
        for s in range(4):
            for a in range(96):
                for f in range(3):
                    for k in range(2):
                        for p in range(2):
                            code=int(view[s,a,f,k,p]);re=code&15;im=code>>4
                            if re>=8:re-=16
                            if im>=8:im-=16
                            expected[2*s+k,a,f,p]=re*re+im*im
        self.assertTrue(np.array_equal(local_power(view,3),expected[:,3].transpose(2,0,1)))
        self.assertEqual(int(local_power(view,3)[1,3,2]),65)
        reference=expected.astype(np.float32).mean(1,dtype=np.float32).transpose(2,0,1)
        self.assertTrue(np.array_equal(antenna_mean(view),reference))

    def test_box_pixel_centres_and_time_frequency_orientation(self):
        y=rasterize([[1,0,3,2]],(4,3));expected=np.zeros((4,3),bool);expected[1:3,:2]=True
        self.assertTrue(np.array_equal(y,expected))
        y=rasterize([[.6,.6,2.4,2.4]],(4,3));self.assertEqual(int(y.sum()),1);self.assertTrue(y[1,1])
        with self.assertRaises(ValueError):rasterize([[0,0,5,2]],(4,3))

    def test_date_group_split_is_seeded_and_isolated(self):
        frames=[]
        for day in range(30):
            for p in [0,1]:
                for decision in ['rfi','clean']:frames.append(dict(group=f'd{day:02}',pol=p,decision=decision))
        a=group_split(frames,trials=500);b=group_split(frames,trials=500)
        self.assertEqual(a,b);self.assertEqual(set(a),{v['group'] for v in frames});self.assertEqual(set(a.values()),{'train','val','test'})

    def test_pseudo_pool_excludes_held_dates_and_reserved_human_pairs(self):
        p={'human':[dict(group=s,event=s,split=s) for s in ['train','val','test']],
           'candidates':[dict(key='new',group='train',event='train',split='train')],
           'reserved_human_pairs':['human']}
        assert_isolation(p)
        p['candidates'][0]['group']='test'
        with self.assertRaises(AssertionError):assert_isolation(p)
        p['candidates'][0].update(group='train',key='human')
        with self.assertRaises(AssertionError):assert_isolation(p)

    def test_disagreements_are_ignored_not_clean(self):
        cut={'positive_cut':int(.8*(BINS-1)),'negative_cut':int(.2*(BINS-1))}
        a=np.array([.99,.99,.01,.5,.01]);b=np.array([.99,.01,.01,.9,.5])
        y,v=consensus(a,b,cut,cut)
        self.assertTrue(np.array_equal(y,[1,0,0,0,0]));self.assertTrue(np.array_equal(v,[1,0,1,0,0]))
        union,_=consensus(a,b,cut,cut,policy='union');self.assertTrue((union>=y).all())

    def test_validation_precision_and_negative_tail_gates(self):
        ph=np.zeros((2,BINS),np.int64);nh=ph.copy()
        ph[0,2000]=100;ph[1,60000]=900;nh[0,1000]=10000;nh[0,4000]=10000;nh[1,60000]=20
        c=calibration(ph,nh)
        self.assertEqual(c['positive_cut'],60000);self.assertEqual(c['negative_cut'],1999)
        self.assertGreaterEqual(c['validation_positive_precision'],.9)
        self.assertLessEqual(float(ph[:,:c['negative_cut']+1].sum()/ph.sum()),.05)
        self.assertLess(c['negative_cut'],c['positive_cut'])

    def test_empty_pseudo_masks_match_human_only_updates_exactly(self):
        torch.manual_seed(163);a=ContextSegmentationModel(False);b=ContextSegmentationModel(False);b.load_state_dict(a.state_dict())
        oa=torch.optim.Adam(a.parameters(),lr=3e-4);ob=torch.optim.Adam(b.parameters(),lr=3e-4)
        x=torch.randn(1,4,16,20);y=torch.zeros(1,2,16,20);y[:,:,3:6,5:8]=1
        valid=torch.ones_like(y,dtype=torch.bool);empty=torch.zeros_like(valid)
        for _ in range(3):
            oa.zero_grad();loss_on_valid(a(x),y,valid).backward();oa.step()
            ob.zero_grad();loss=(loss_on_valid(b(x),y,valid)+.25*loss_on_valid(b(x),1-y,empty,balanced=True));loss.backward();ob.step()
        self.assertTrue(all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters())))

    def test_precision_fallback_is_validation_controlled_and_recorded(self):
        ph=np.zeros((2,BINS),np.int64);nh=ph.copy();ph[0,50000]=800;nh[0,50000]=150
        c=calibration(ph,nh)
        self.assertEqual(c['requested_precision'],.9);self.assertEqual(c['precision_target_used'],.8)
        self.assertEqual(c['positive_cut'],50000);self.assertGreaterEqual(c['validation_positive_precision'],.8)
        strict=calibration(ph,nh,fallback_precision=None)
        self.assertEqual(strict['positive_cut'],BINS)

    def test_test_loader_is_blocked_before_frozen_evaluation(self):
        with self.assertRaises(ValueError):HumanDataset(Path('/unused'),{},'test')

    def test_local_and_context_normalization_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);t=np.arange(4096,dtype=np.uint16)[:,None];f=np.arange(384,dtype=np.uint16)[None,:]
            local=np.stack([(t+f)%32,(t+2*f)%40]).astype(np.uint8)
            context=local.astype(np.float32)*.25+5
            np.save(root/'local.npy',local);np.save(root/'mean.npy',context)
            target=np.zeros_like(local,dtype=bool);target[:,1:3,:2]=True;valid=np.ones_like(target)
            pack_masks(root/'labels.npz',target,valid)
            item=dict(power='local.npy',context='mean.npy',mask='labels.npz')
            n=fit_normalization(root,[item])
            np.testing.assert_allclose(np.array(n['mean'])[2:],np.array(n['mean'])[:2]*.25+5,rtol=1e-7)
            np.testing.assert_allclose(np.array(n['std'])[2:],np.array(n['std'])[:2]*.25,rtol=1e-7)
            self.assertEqual(n['negative_pixels'][:2],n['negative_pixels'][2:])


if __name__=='__main__':unittest.main(verbosity=2)

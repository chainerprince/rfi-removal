"""Checks for frozen transfer preprocessing, feed identity and annotation validity."""
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from cs163_rfi.transfer_evaluation import (normalize, context_antennas, mean_power,
    evaluate_real, source_overlap, raw_context, score_image, official_decoder_check)
from cs163_rfi.weak_data import POWER, pack_masks, local_power


class Detector(torch.nn.Module):
    def forward(self,x): return x[:,:1]


class TransferChecks(unittest.TestCase):
    def test_exact_float_and_uint8_robust_rule(self):
        for x in [np.arange(35,dtype=np.uint8).reshape(5,7),
                  np.arange(35,dtype=np.float32).reshape(5,7)/7]:
            q=np.percentile(x,[25,50,75]); scale=max(float((q[2]-q[0])/1.3489795003921634),1.)
            actual,stats=normalize(x)
            # Frozen parameter JSON stores Python floats; preserve NumPy2 scalar promotion.
            np.testing.assert_array_equal(actual,((x-float(q[1]))/scale).astype(np.float32))
            self.assertEqual(stats,dict(mean=q[1],std=scale))

    def test_context_uses_target_and_correct_feed_axis(self):
        x=np.zeros((3,96,5,2),np.uint8)
        x[:,:,:,0]=np.arange(96)[None,:,None]
        x[:,:,:,1]=100
        ants=context_antennas(96,42)
        self.assertEqual(len(set(ants)),10); self.assertIn(42,ants)
        np.testing.assert_array_equal(ants,context_antennas(96,42))
        b,selected=mean_power(x,42,0)
        np.testing.assert_array_equal(selected,ants)
        np.testing.assert_array_equal(b,np.full((3,5),ants.mean(),np.float32))
        a,_=mean_power(x,42,1,count=96)
        np.testing.assert_array_equal(a,np.full((3,5),100,np.float32))

    def test_packed_context_matches_local_voltage_sample_order(self):
        # Both final axes have size two: an erroneous time/feed swap preserves
        # all shapes, so the independent local-power decoder must be the oracle.
        view=np.random.default_rng(9).integers(0,256,(3,96,5,2,2),dtype=np.uint8)
        for pol in (0,1):
            for count in (10,96):
                with patch('cs163_rfi.transfer_evaluation.raw_view',return_value=view):
                    actual,ants=raw_context('unused',42,pol,count=count)
                explicit=np.stack([local_power(view,int(ant))[pol] for ant in ants]).astype(np.float32).mean(axis=0)
                np.testing.assert_array_equal(actual,explicit)
                # Demonstrate that the former swapped-axis expression fails.
                wrong=np.stack([POWER[view[:,ant,:,pol,:]].transpose(0,2,1).reshape(6,5)
                                for ant in ants]).astype(np.float32).mean(axis=0)
                self.assertFalse(np.array_equal(wrong,explicit))

    def test_official_check_matches_independent_complex_voltage_layout(self):
        view=np.random.default_rng(31).integers(0,256,(3,96,5,2,2),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'raw.npy';np.save(file,view.reshape(-1))
            def voltages(raw,channels,device):
                values=np.asarray(raw,dtype=np.int16).reshape(view.shape)
                real=((values&15)+8)%16-8
                imag=((values>>4)+8)%16-8
                complex_values=(real+1j*imag).astype(np.complex64)
                native=complex_values.transpose(0,3,1,2,4).reshape(6,96,5,2)
                return torch.from_numpy(native[:,:,channels,:])
            domains=types.SimpleNamespace(voltages=voltages,__file__=str(file))
            kit=types.ModuleType('dsa110_rfi');kit.domains=domains
            with patch.dict('sys.modules',{'dsa110_rfi':kit}), patch('cs163_rfi.transfer_evaluation.raw_view',return_value=view):
                result=official_decoder_check(file,42,channels=(0,2,4))
            self.assertTrue(result['passed'])
            self.assertEqual([r['feed'] for r in result['records']],['B','A'])
            self.assertTrue(all(r['exact_equal'] and max(r['max_absolute_errors'].values())==0 for r in result['records']))

    def test_score_uses_canonical_float32_power_arithmetic(self):
        class Capture(torch.nn.Module):
            def forward(self,x):
                self.input=x.detach().cpu().numpy().copy()
                return torch.zeros((1,1,*x.shape[-2:]))
        native=np.arange(35,dtype=np.uint8).reshape(5,7)
        context=native.astype(np.float32)/3
        detector=Capture()
        score_image(detector,native,context,np.zeros(native.shape,bool),np.ones(native.shape,bool))
        expected=normalize(native.astype(np.float32))[0]
        np.testing.assert_array_equal(detector.input[0,0],expected)
        np.testing.assert_array_equal(detector.input[0,1],normalize(context)[0])
        self.assertFalse(np.array_equal(expected,normalize(native)[0]))

    def test_ignore_unannotated_feed_and_preserve_historical_test(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); local=np.ones((2,2,384),np.uint8)
            np.save(root/'power.npy',local)
            y=np.zeros_like(local,bool);v=np.zeros_like(y);y[0,:,10]=True;v[0]=True
            pack_masks(root/'mask.npz',y,v)
            item=dict(key='test',split='test',labels=[dict(pol=0)],power='power.npy',mask='mask.npz')
            p=dict(human=[item,dict(item,key='train',split='train')])
            result=evaluate_real(Detector(),root,p,lambda item,pol:local[pol])
            self.assertEqual(len(result['images']),1)
            self.assertEqual(result['per_feed']['B']['positive_pixels'],2)
            self.assertEqual(result['per_feed']['A']['positive_pixels'],0)
            with self.assertRaises(ValueError):
                evaluate_real(Detector(),root,p,lambda item,pol:local[pol],cohort='all_human')
            v[1]=True;pack_masks(root/'mask.npz',y,v)
            with self.assertRaises(ValueError):
                evaluate_real(Detector(),root,p,lambda item,pol:local[pol])

    def test_overlap_includes_templates_but_not_validation_sources(self):
        p=dict(human=[dict(key='a',split='test',block='one',event='template'),
                      dict(key='b',split='test',block='two',event='validation')])
        records=[dict(background=dict(split='train',id='one',event='train'),
                      events=[dict(source=dict(event='template'))]),
                 dict(background=dict(split='val',id='two',event='validation'),events=[])]
        audit=source_overlap(p,records)
        self.assertEqual(audit['overlapping_inputs'],1)
        self.assertTrue(audit['items'][0]['event_overlap'])
        self.assertFalse(audit['items'][1]['block_overlap'])


if __name__=='__main__': unittest.main()

"""Scientific checks for the supplied model-depth notebook and its installed-kit adapter."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi.injection_depth import PlainCNN,Week2CNN,masked_loss,histogram,histogram_ap,calibrate

torch.set_num_threads(1)

class DepthChecks(unittest.TestCase):
    def test_supplied_code_parity_except_package_loading(self):
        source=Path(os.environ.get('RFI_DEPTH_NOTEBOOK','executed_notebooks/RFI_injection_model-depth_experiment.ipynb'))
        if not source.is_file():
            if os.environ.get('RFI_DEPTH_NOTEBOOK'):self.fail('Configured original notebook reference is missing.')
            self.skipTest('Original private notebook not present; set RFI_DEPTH_NOTEBOOK for reference parity.')
        n=json.loads(source.read_text());original=ast.parse(''.join(n['cells'][4]['source']))
        import cs163_rfi.injection_depth as implementation
        actual=ast.parse(Path(implementation.__file__).read_text())
        strip=lambda tree:[ast.dump(node,include_attributes=False) for node in tree.body if not isinstance(node,ast.FunctionDef) or node.name!='configure_kit']
        self.assertEqual(strip(original),strip(actual))

    def test_depth_parameter_counts_and_native_geometry(self):
        for depth,count in [(2,2497),(4,7137),(8,16417)]:
            model=PlainCNN(depth,16)
            self.assertEqual(sum(p.numel() for p in model.parameters()),count)
            self.assertEqual(sum(isinstance(m,torch.nn.Conv2d) and m.kernel_size==(3,3) for m in model.modules()),depth)
            self.assertEqual(model(torch.randn(1,1,32,48)).shape,(1,1,32,48))
        self.assertEqual(sum(p.numel() for p in PlainCNN(8,6).parameters()),2377)

    def test_receptive_fields_are_5_9_17(self):
        for depth in [2,4,8]:
            model=PlainCNN(depth,1)
            with torch.no_grad():
                for m in model.modules():
                    if isinstance(m,torch.nn.Conv2d):m.weight.fill_(1);m.bias.fill_(0)
            x=torch.ones(1,1,48,48,requires_grad=True);model(x)[0,0,24,24].backward()
            coords=torch.nonzero(x.grad[0,0]);extent=coords.max(0).values-coords.min(0).values+1
            self.assertEqual(extent.tolist(),[2*depth+1]*2)

    def test_ignore_pixels_have_no_direct_loss_gradient(self):
        z=torch.zeros(1,1,8,8,requires_grad=True);y=torch.ones_like(z);valid=torch.ones_like(z,dtype=torch.bool);valid[:,:,:,4:]=False
        masked_loss(z,y,valid).backward()
        self.assertEqual(float(z.grad[:,:,:,4:].abs().sum()),0.)
        self.assertGreater(float(z.grad[:,:,:,:4].abs().sum()),0.)
        with self.assertRaises(ValueError):masked_loss(z,y,torch.zeros_like(valid))

    def test_ap_ties_ignore_and_cutoff(self):
        p=np.array([.1,.1,.3,.8,.9,.99]);y=np.array([0,1,0,1,0,1],bool);valid=np.array([1,1,1,1,1,0],bool)
        h=histogram(p,y,valid,bins=16);q=np.floor(p*15)
        self.assertAlmostEqual(histogram_ap(h),average_precision_score(y[valid],q[valid]),places=14)
        cut=calibrate(h,.34);self.assertLessEqual(h[1,cut:].sum()/h[1].sum(),.34)
        if cut>0:self.assertGreater(h[1,cut-1:].sum()/h[1].sum(),.34)

    def test_depth_changes_do_not_change_sample_order(self):
        orders=[]
        for depth in [2,4,8]:
            torch.manual_seed(163);PlainCNN(depth,16)
            g=torch.Generator().manual_seed(163)
            loader=torch.utils.data.DataLoader(list(range(30)),batch_size=1,shuffle=True,generator=g)
            orders.append([int(x) for x in loader])
        self.assertEqual(orders[0],orders[1]);self.assertEqual(orders[1],orders[2])

    def test_normalization_uses_only_valid_certified_clean_training_pixels(self):
        from cs163_rfi import injection_depth as implementation
        frame=pd.DataFrame([dict(sample_id='clean_train',split='train',family='clean'),
            dict(sample_id='rfi_train',split='train',family='carrier'),
            dict(sample_id='clean_val',split='validation',family='clean'),
            dict(sample_id='clean_test',split='test',family='clean')])
        power=np.array([[1.,3.,999.]],np.float32);truth=np.array([[False,False,True]]);valid=np.array([[True,True,False]])
        seen=[]
        def reader(row):seen.append(row.sample_id);return power,truth,valid
        with patch.object(implementation,'read_arrays',reader):result=implementation.fit_normalization(frame)
        self.assertEqual(seen,['clean_train']);self.assertEqual(result,dict(mean=2.,std=1.,clean_pixel_count=2))

if __name__=='__main__':unittest.main(verbosity=2)

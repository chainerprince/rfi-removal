"""Scientific controls isolate context from a small parameter-count increase."""
import unittest
import numpy as np
import torch
from cs163_rfi import context_diagnosis as exp
from cs163_rfi.depth_ablation import ContextCNN

class Checks(unittest.TestCase):
    def test_parameter_control_matches_full_context_initialization(self):
        torch.manual_seed(163);full=ContextCNN()
        torch.manual_seed(163);local=exp.build_component('robust_local_capacity')
        self.assertEqual(sum(p.numel() for p in full.parameters()),sum(p.numel() for p in local.parameters()))
        self.assertEqual(list(full.state_dict()),list(local.state_dict()))
        for key in full.state_dict():self.assertTrue(torch.equal(full.state_dict()[key],local.state_dict()[key]))
    def test_geometry(self):
        for arm,(_,context) in exp.ARMS.items():
            model=exp.build_component(arm)
            self.assertEqual(model(torch.randn(1,2 if context else 1,32,48)).shape,(1,1,32,48))
    def test_local_control_cannot_use_remote_pixels(self):
        model=exp.build_component('robust_local_capacity')
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m,torch.nn.Conv2d):m.weight.fill_(.01);m.bias.fill_(.01)
        x=torch.ones(1,2,40,40,requires_grad=True);model(x)[0,0,20,20].backward()
        self.assertEqual(float(x.grad[0,:,0,:].abs().sum()),0)
        self.assertEqual(float(x.grad[0,:,:,0].abs().sum()),0)
        self.assertGreater(float(x.grad.abs().sum()),0)
if __name__=='__main__':torch.set_num_threads(1);unittest.main(verbosity=2)

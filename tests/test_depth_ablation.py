"""Checks before launching the normalization/context diagnostic."""
import unittest
import numpy as np
import torch
from cs163_rfi.depth_ablation import robust_parameters, ContextCNN

class AblationChecks(unittest.TestCase):
    def test_exact_robust_statistics(self):
        rng=np.random.default_rng(10)
        for shape in [(4,8),(31,17),(32,32)]:
            x=rng.integers(0,256,shape,dtype=np.uint8);q=np.percentile(x,[25,50,75]);n=robust_parameters(x)
            self.assertAlmostEqual(n['mean'],q[1]);self.assertAlmostEqual(n['std'],max((q[2]-q[0])/1.3489795003921634,1.))
        self.assertEqual(robust_parameters(np.full((8,8),7,np.uint8)),dict(mean=7.,std=1.))
    def test_antenna_average_axis_and_context_geometry(self):
        x=np.arange(4*3*8*2,dtype=np.uint8).reshape(4,3,8,2)
        mean=x[:,:,:,0][:,[0,2],:].astype(np.float32).mean(axis=1)
        np.testing.assert_array_equal(mean,(x[:,0,:,0].astype(np.float32)+x[:,2,:,0])/2)
        model=ContextCNN();self.assertEqual(model(torch.randn(1,2,32,48)).shape,(1,1,32,48))
    def test_axial_context_reaches_beyond_local_receptive_field(self):
        from cs163_rfi.context_models import AxialContext
        context=AxialContext(1)
        with torch.no_grad():context.mix[0].weight.fill_(1);context.mix[0].bias.fill_(1)
        x=torch.ones(1,1,40,40,requires_grad=True);context(x)[0,0,20,20].backward()
        self.assertGreater(float(x.grad[0,0,0,20]),0)
        self.assertGreater(float(x.grad[0,0,20,0]),0)
        self.assertEqual(float(x.grad[0,0,0,0]),0)
if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)

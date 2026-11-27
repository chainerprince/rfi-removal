"""Controlled-depth geometry, parity and context checks before GPU preflight."""
import unittest
import tempfile
from pathlib import Path
import torch
from cs163_rfi import context_depth
from cs163_rfi.depth_ablation import ContextCNN

class Checks(unittest.TestCase):
    def test_depth_eight_exact_initialization_forward_and_gradients(self):
        torch.manual_seed(19); a=ContextCNN()
        torch.manual_seed(19); b=context_depth.model(8)
        self.assertEqual(list(a.state_dict()),list(b.state_dict()))
        for k in a.state_dict(): self.assertTrue(torch.equal(a.state_dict()[k],b.state_dict()[k]))
        x=torch.randn(1,2,24,32)
        left=a(x);right=b(x);self.assertTrue(torch.equal(left,right))
        left.sum().backward();right.sum().backward()
        for p,q in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(p.grad,q.grad))
    def test_frozen_loader_strictly_reloads_shallow_models(self):
        from cs163_rfi.transfer_evaluation import frozen_model
        from cs163_rfi.real_scaling import sha256
        with tempfile.TemporaryDirectory() as folder:
            for depth in [2,4]:
                source=context_depth.model(depth).eval(); file=Path(folder)/f'{depth}.pt'
                config=dict(depth=depth,robust_normalization=True,axial_pooling=True,retained_antenna_mean=True,feed='B')
                torch.save(dict(model=source.state_dict(),config=config,validation=dict(ap=.2)),file)
                loaded,meta=frozen_model(file,expected_sha256=sha256(file),factory=lambda:context_depth.model(depth))
                x=torch.randn(1,2,24,32)
                self.assertTrue(torch.equal(source(x),loaded(x)))
                self.assertEqual(meta['config'],config)
                self.assertEqual(meta['frozen_validation'],dict(ap=.2))

    def test_depth_geometry_and_context_preserved(self):
        counts=[]
        for depth in context_depth.DEPTHS:
            m=context_depth.model(depth); counts.append(sum(p.numel() for p in m.parameters()))
            self.assertEqual(sum(isinstance(x,torch.nn.Conv2d) and x.kernel_size==(3,3) for x in m.modules()),depth)
            self.assertEqual(m.features[0].in_channels,2)
            self.assertEqual(m(torch.randn(1,2,24,32)).shape,(1,1,24,32))
            self.assertTrue(hasattr(m,'context'))
        self.assertEqual(counts,[3425,8065,17345])
        with self.assertRaises(ValueError):context_depth.model(3)

if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()

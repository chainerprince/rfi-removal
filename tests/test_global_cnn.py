"""Global-CNN state compatibility and original input feature construction."""
import unittest
import numpy as np
import torch
from cs163_rfi.global_cnn import GlobalCNN,make_global_input,make_global_features
from cs163_rfi.context_models import ContextSegmentationModel


class Checks(unittest.TestCase):
    def test_antenna_axis_and_separate_fixed_normalization(self):
        p=np.zeros((8,10,128,1),np.uint8)
        p[:,:,:,0]=np.arange(8)[:,None,None]+np.arange(10)[None,:,None]+np.arange(128)[None,None,:]%5
        original=p.copy();norm=dict(local_mean=4.257218322753906,local_std=4.2564571117143295,
            mean_mean=4.257218322753906,mean_std=1.3458008871206144)
        x=make_global_input(p,3,norm)
        self.assertEqual(x.shape,(2,8,128));self.assertEqual(x.dtype,np.float32)
        expected_local=(p[:,3,:,0].astype(np.float32)-np.float32(norm['local_mean']))/np.float32(norm['local_std'])
        expected_mean=(p[:,:,:,0].astype(np.float32).mean(axis=1,dtype=np.float32)-np.float32(norm['mean_mean']))/np.float32(norm['mean_std'])
        np.testing.assert_array_equal(x[0],expected_local);np.testing.assert_array_equal(x[1],expected_mean)
        np.testing.assert_array_equal(p,original)
        self.assertFalse(np.array_equal(x[0],x[1]))
    def test_state_keys_weights_and_outputs_match_reference_architecture(self):
        torch.set_num_threads(1)
        torch.manual_seed(163);reference=ContextSegmentationModel(use_skips=False,base=8,in_channels=2,out_channels=1)
        torch.manual_seed(163);model=GlobalCNN()
        self.assertEqual(list(model.state_dict()),list(reference.state_dict()))
        self.assertEqual(sum(p.numel() for p in model.parameters()),30604)
        for key,value in reference.state_dict().items():self.assertTrue(torch.equal(value,model.state_dict()[key]))
        model.load_state_dict(reference.state_dict(),strict=True)
        x=torch.randn(1,2,24,32)
        self.assertTrue(torch.equal(model(x),reference(x)))
    def test_transfer_features_keep_native_384_width_and_fixed_statistics(self):
        local=np.arange(12*384,dtype=np.float32).reshape(12,384)%77
        mean=(local+np.float32(7))/np.float32(2)
        norm=dict(local_mean=4.257218322753906,local_std=4.2564571117143295,
            mean_mean=4.257218322753906,mean_std=1.3458008871206144)
        full=make_global_features(local,mean,norm)
        prefix=make_global_features(local[:,:128],mean[:,:128],norm)
        self.assertEqual(full.shape,(2,12,384));self.assertEqual(full.dtype,np.float32)
        np.testing.assert_array_equal(full[:,:,:128],prefix)
        np.testing.assert_array_equal(full[0],(local-np.float32(norm['local_mean']))/np.float32(norm['local_std']))
        with torch.inference_mode():self.assertEqual(GlobalCNN()(torch.from_numpy(full[None])).shape,(1,1,12,384))
        with self.assertRaises(ValueError):make_global_features(local,mean[:,:128],norm)

    def test_reject_wrong_dataset_or_normalization(self):
        p=np.ones((8,10,128,1),np.float32);norm=dict(local_mean=2.,local_std=3.,mean_mean=4.,mean_std=2.)
        with self.assertRaises(ValueError):make_global_input(p[:,:,:64],0,norm)
        with self.assertRaises(ValueError):make_global_input(p,10,norm)
        with self.assertRaises(ValueError):make_global_input(p,0,dict(norm,mean_std=0))
        with self.assertRaises(ValueError):make_global_input(p*np.nan,0,norm)


if __name__=='__main__':unittest.main()

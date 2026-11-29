"""Original frozen-model transfer must retain feed, antenna, frequency and ignore axes."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from cs163_rfi.synthetic_transfer import injection_arrays, run_injection_test, NORMALIZATION
from cs163_rfi.global_cnn import make_global_features


class Checks(unittest.TestCase):
    def test_independent_feeds_and_packed_frequency_ignore(self):
        power=np.arange(8*10*16*2,dtype=np.float32).reshape(8,10,16,2)%127
        truth=np.zeros_like(power,bool);ignored=truth.copy()
        truth[3,7,14,1]=True;truth[2,7,4,0]=True;ignored[3,7,14,1]=True
        packed=np.packbits(truth,axis=2);ip=np.packbits(ignored,axis=2)
        local,y,v=injection_arrays(power,packed,ip,7,1)
        np.testing.assert_array_equal(local,power[:,7,:,1]);np.testing.assert_array_equal(y,truth[:,7,:,1])
        np.testing.assert_array_equal(v,~ignored[:,7,:,1]);self.assertFalse(v[3,14])
        _,other,_=injection_arrays(power,packed,ip,7,0);self.assertTrue(other[2,4]);self.assertFalse(other[3,14])
        mean=power.astype(np.float32).mean(axis=1,dtype=np.float32)
        features=make_global_features(local,mean[:,:,1],NORMALIZATION)
        np.testing.assert_array_equal(features[0],(local-np.float32(NORMALIZATION['local_mean']))/np.float32(NORMALIZATION['local_std']))
        np.testing.assert_array_equal(features[1],(mean[:,:,1]-np.float32(NORMALIZATION['mean_mean']))/np.float32(NORMALIZATION['mean_std']))

    def test_wrong_checkpoint_rejected_before_any_dataset_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);wrong=root/'wrong.pt';wrong.write_bytes(b'not the original synthetic weights')
            with self.assertRaisesRegex(ValueError,'Checkpoint fingerprint differs'):
                run_injection_test(wrong,root/'missing_metadata.json',root/'missing_data',root/'output',device='cpu')
            self.assertFalse((root/'output').exists())

    def test_incompatible_axes_rejected(self):
        power=np.zeros((8,10,16,2),np.uint8);mask=np.zeros((8,10,2,2),np.uint8)
        with self.assertRaises(ValueError):injection_arrays(power[:,:9],mask,mask,0,0)
        with self.assertRaises(ValueError):injection_arrays(power,mask[:,:,:1],mask,0,0)
        with self.assertRaises(ValueError):injection_arrays(power,mask,mask,0,2)


if __name__=='__main__':unittest.main()

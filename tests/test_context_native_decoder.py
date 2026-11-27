"""Independent native-decoder axis and mask checks for final rescoring."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scripts.verify_context_depth import direct,context
from cs163_rfi.transfer_evaluation import normalize


class NativeDecoder(unittest.TestCase):
    def test_feed_antenna_time_frequency_and_ignore_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);power=np.random.default_rng(12).integers(0,40,(8,3,16,2),dtype=np.uint8)
            truth=np.zeros_like(power,bool);ignore=np.zeros_like(power,bool)
            truth[2,1,7,1]=True;ignore[5,1,9,1]=True
            np.save(p/'power.npy',power)
            np.save(p/'rfi_mask.npy',np.packbits(truth,axis=2))
            np.save(p/'ignore_mask.npy',np.packbits(ignore,axis=2))
            context.cache_clear()
            x,y,v=direct(SimpleNamespace(recording_path=str(p),antenna=1,pol=1),(0,1,2))
            self.assertTrue(np.array_equal(x[0],normalize(power[:,1,:,1].astype(np.float32))[0]))
            expected=power[:,:,:,1][:,[0,1,2],:].astype(np.float32).mean(axis=1)
            self.assertTrue(np.array_equal(x[1],normalize(expected)[0]))
            self.assertTrue(np.array_equal(y,truth[:,1,:,1]))
            self.assertTrue(np.array_equal(v,~ignore[:,1,:,1]))
            self.assertTrue(y[2,7]);self.assertFalse(v[5,9])
            self.assertEqual(x.dtype,np.float32)
            context.cache_clear()


if __name__=='__main__':unittest.main()

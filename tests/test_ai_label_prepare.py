"""Inclusive automated boxes must match their rendered PNG coordinates."""
import unittest
import numpy as np
from cs163_rfi.ai_label_prepare import automatic_mask
from cs163_rfi.weak_data import rasterize


class Checks(unittest.TestCase):
    def test_inclusive_endpoints_native_axes_and_single_pixel(self):
        boxes=[{'box':[0,0,7,0]},{'box':[7,5,7,5]},{'box':[2,2,3,3]}]
        mask=automatic_mask(boxes,shape=(8,6))
        expected=np.zeros((8,6),bool);expected[:,0]=True;expected[7,5]=True;expected[2:4,2:4]=True
        np.testing.assert_array_equal(mask,expected)
        self.assertEqual(int(mask.sum()),13)
        # Human boxes retain their separate upper-exclusive convention.
        self.assertEqual(int(rasterize([[2,2,3,3]],shape=(8,6)).sum()),1)
        self.assertEqual(int(automatic_mask([{'box':[2,2,3,3]}],shape=(8,6)).sum()),4)

    def test_invalid_coordinates_fail_instead_of_silent_clipping(self):
        for box in ([0,0,8,5],[2,2,1,3],[0.,0,1,1],[True,0,1,1]):
            with self.assertRaises(ValueError):automatic_mask([{'box':box}],shape=(8,6))
        self.assertFalse(automatic_mask([],shape=(8,6)).any())


if __name__=='__main__':unittest.main()

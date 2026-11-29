"""Independence of normalization and source/test reservations for the new grid."""
import unittest
import numpy as np
from cs163_rfi.ai_label_data import normalize_features, split_source_groups, IQR_DIVISOR


class Checks(unittest.TestCase):
    def test_float_context_and_independent_feed_statistics(self):
        image=np.linspace(0.125,9.875,48,dtype=np.float32).reshape(6,8)
        x=np.stack([image,image+100,image/3,image*7])
        original=x.copy();actual,stats=normalize_features(x)
        for i in range(4):
            q=np.percentile(x[i],[25,50,75],method='linear')
            scale=np.float32(max((q[2]-q[0])/IQR_DIVISOR,1))
            np.testing.assert_array_equal(actual[i],(x[i]-np.float32(q[1]))/scale)
        x[1]*=20
        changed,_=normalize_features(x)
        np.testing.assert_array_equal(changed[[0,2,3]],actual[[0,2,3]])
        self.assertNotEqual(stats['median'][2],float(int(stats['median'][2])))
        np.testing.assert_array_equal(original[0],image)
        flat,meta=normalize_features(np.full((4,6,8),5,np.float32))
        self.assertTrue((flat==0).all());self.assertEqual(meta['scale'],[1.]*4)

    def test_nonfinite_or_wrong_channel_input_rejected(self):
        for x in [np.ones((2,6,8)),np.full((4,6,8),np.nan),np.full((4,6,8),-1)]:
            with self.assertRaises(ValueError):normalize_features(x)

    def test_whole_group_assignment_and_reservations_are_order_independent(self):
        rows=[dict(frame_id=f'{g}-{a}',block=f'block{g}',source_group=f'event{g}')
              for g in range(12) for a in range(3)]
        kwargs=dict(reserved_frames=['0-0'],reserved_blocks=['block1'],reserved_groups=['event2'])
        a=split_source_groups(rows,**kwargs);b=split_source_groups(list(reversed(rows)),**kwargs)
        self.assertEqual(a,b)
        for r in rows:
            if r['frame_id'] in a['assignments']:
                self.assertEqual(a['assignments'][r['frame_id']],a['group_assignment'][r['source_group']])
        self.assertEqual(set(a['excluded_frame_ids']),{'0-0',*[f'1-{i}' for i in range(3)],*[f'2-{i}' for i in range(3)]})
        self.assertEqual(set(a['frame_counts']),{'train','validation'})
        # Changing source names or image labels is never inferred by this helper.
        with self.assertRaises(ValueError):split_source_groups(rows+rows[:1])
        inconsistent=[dict(rows[0]),dict(rows[1],source_group='other')]
        with self.assertRaises(ValueError):split_source_groups(inconsistent)
        with self.assertRaises(ValueError):split_source_groups(rows[:3])


if __name__=='__main__':unittest.main()

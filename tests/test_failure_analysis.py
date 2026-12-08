"""Scoring and measurement checks for the Global CNN failure analysis, without private datasets."""
import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from cs163_rfi import failure_common as common
from cs163_rfi import failure_compare as compare
from cs163_rfi import failure_human as human


def histogram(scores, labels):
    b = common.score_bins(scores.astype(np.float16))
    return np.stack([np.bincount(b[labels], minlength=common.NBINS),
                     np.bincount(b[~labels], minlength=common.NBINS)])


class Scoring(unittest.TestCase):
    def test_score_bins_keep_the_order_of_float16_logits(self):
        x = np.sort(np.random.default_rng(0).normal(0, 30, 5000)).astype(np.float16)
        self.assertTrue(np.all(np.diff(common.score_bins(x)) >= 0))
        self.assertLess(common.score_bins(np.float16(-0.5)), common.score_bins(np.float16(0.5)))

    def test_ap_from_histograms_matches_scikit_learn(self):
        rng = np.random.default_rng(1)
        labels = rng.random(20000) < 0.05
        scores = rng.normal(0, 1, labels.size) + 2.0 * labels
        h = histogram(scores, labels)
        # pixels in one bin are tied; scikit-learn also shares ties, so AP on the bins is identical
        binned = common.score_bins(scores.astype(np.float16))
        self.assertAlmostEqual(common.ap_from_hist(h), average_precision_score(labels, binned), places=12)
        # and the bins (about 1.5% wide) change AP only slightly against the unbinned scores
        self.assertAlmostEqual(common.ap_from_hist(h), average_precision_score(labels, scores), delta=5e-3)

    def test_threshold_bin_reaches_the_requested_precision(self):
        rng = np.random.default_rng(2)
        labels = rng.random(50000) < 0.1
        h = histogram(rng.normal(0, 1, labels.size) + 1.5 * labels, labels)
        thr, recall = common.threshold_bin(h, 0.5)
        tp, fp = h[0, thr:].sum(), h[1, thr:].sum()
        self.assertGreaterEqual(tp / (tp + fp), 0.5)
        self.assertAlmostEqual(recall, tp / h[0].sum())

    def test_fixing_every_false_alarm_or_every_miss_gives_ap_one(self):
        rng = np.random.default_rng(3)
        labels = rng.random(20000) < 0.05
        h = histogram(rng.normal(0, 1, labels.size) + labels, labels)
        base = np.zeros((2, common.NBINS + 2), np.int64)
        base[:, 1:-1] = h
        cat = {"noise": h[1], "faint": h[0]}
        self.assertAlmostEqual(common.ap_from_hist(human.fix(base, "noise", cat)), 1.0)
        self.assertAlmostEqual(common.ap_from_hist(human.fix(base, "faint", cat)), 1.0)
        self.assertLess(common.ap_from_hist(base), 1.0)


class MeasuredExcess(unittest.TestCase):
    def test_a_boxed_line_has_its_injected_excess(self):
        rng = np.random.default_rng(4)
        power = rng.exponential(10.0, (common.W, common.H)).astype(np.float32)     # (time, channel)
        power[:, 100] *= 1.5                                                       # a line at +0.5
        boxes = [(0, 95, 4096, 106, "horizontal")]                                 # 11 channels around it
        q = human.frame_quantities(power, boxes)
        self.assertAlmostEqual(q["est"][100, 0], 0.5, delta=0.05)                  # the line's row
        self.assertLess(abs(q["est"][96, 0]), 0.05)                                # an empty row in the box
        self.assertAlmostEqual(q["box_excess"][0], 0.5 / 11, delta=0.02)          # the box is mostly empty
        self.assertTrue(q["near"][94, 0] and not q["near"][90, 0])


class BoxStatistics(unittest.TestCase):
    def test_overlapping_boxes_are_counted_once(self):
        boxes = [(0, 0, 10, 4, "horizontal"), (5, 0, 15, 4, "horizontal")]       # 40 + 40 pixels, 20 shared
        self.assertEqual(compare.box_stats(boxes), dict(boxes=2, mean_box_pixels=40.0, boxed_pixels=60))

    def test_a_clean_frame_has_no_boxes(self):
        self.assertEqual(compare.box_stats([]), dict(boxes=0, mean_box_pixels=0.0, boxed_pixels=0))

    def test_box_mask_uses_exclusive_upper_bounds(self):
        m = common.box_mask(dict(boxes=[(2, 3, 5, 4, "vertical")]))           # x = time 2..4, y = channel 3
        self.assertEqual(m.shape, (common.H, common.W))
        self.assertEqual(int(m.sum()), 3)
        self.assertTrue(m[3, 2] and m[3, 4] and not m[3, 5] and not m[4, 2])


if __name__ == "__main__":
    unittest.main()

"""Synthetic CPU oracles for exact score AP and paired group bootstrap."""
import warnings
import unittest
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi.exact_metrics import prepare_ap, average_precision, paired_bootstrap
from cs163_rfi.exact_metrics import prepare_group_threshold_ap,threshold_bootstrap


class ExactMetricsChecks(unittest.TestCase):
    def test_cpu_sklearn_oracles(self):
        rng = np.random.default_rng(314159)
        checks = 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for n in [1, 2, 9, 103, 2048]:
                for mode in ['random','ties','extreme','ones','zeros','same']:
                    x = rng.normal(size=n)
                    if mode == 'ties': x = rng.integers(-2,3,n).astype(float)
                    if mode == 'extreme': x = rng.choice([-1e300,-1000.,0.,1000.,1e300],n)
                    if mode == 'same': x[:] = 7
                    y = rng.integers(0,2,n)
                    if mode == 'ones': y[:] = 1
                    if mode == 'zeros': y[:] = 0
                    g = rng.integers(0,7,n)
                    p = prepare_ap(torch.tensor(x), torch.tensor(y), torch.tensor(g), 7)
                    for w in [np.ones(7),rng.random(7),rng.integers(0,5,7),np.zeros(7)]:
                        actual = average_precision(p,w).item()
                        expected = average_precision_score(y,x,sample_weight=w[g]) if np.any(w[g]) else 0.
                        np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=2e-14)
                        checks += 1
            # Freeze numpy legacy resampling and prove exact weighted/repeated equivalence.
            rs = np.random.RandomState(42)
            draws = rs.randint(0,7,size=(1000,7))
            mult = np.stack([np.bincount(row,minlength=7) for row in draws])
            x = rng.integers(-3,4,151).astype(float); y=rng.integers(0,2,151); g=rng.integers(0,7,151)
            ps = [prepare_ap(x,y,g,7),prepare_ap(-x,y,g,7)]
            values = paired_bootstrap(ps,mult).numpy()
            for b in range(1000):
                for a,score in enumerate([x,-x]):
                    ix=np.concatenate([np.flatnonzero(g == group) for group in draws[b]])
                    expected=average_precision_score(y[ix],score[ix])
                    np.testing.assert_allclose(values[b,a],expected,rtol=2e-14,atol=2e-14)
                    checks+=1
        for mode in ['random','ties','ones','zeros','extreme']:
            x=rng.normal(size=1003); y=rng.integers(0,2,1003); g=rng.integers(0,7,1003)
            if mode=='ties': x=rng.integers(-2,3,1003).astype(float)
            if mode=='extreme': x=rng.choice([-1e300,0,1e300],1003)
            if mode=='ones': y[:]=1
            if mode=='zeros': y[:]=0
            sufficient=prepare_group_threshold_ap(x,y,g,7)
            result=threshold_bootstrap(sufficient,mult).numpy()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for b in range(len(mult)):
                    expected=average_precision_score(y,x,sample_weight=mult[b,g])
                    np.testing.assert_allclose(result[b],expected,rtol=2e-14,atol=2e-14)
        p=prepare_group_threshold_ap(np.array([0.,1.,2.]),np.array([0,1,0]),np.array([0,1,2]),3)
        w=np.array([[1,0,2],[0,1,0],[0,0,0]])
        r=threshold_bootstrap(p,w,undefined_nan=True).numpy()
        assert np.isnan(r[[0,2]]).all() and r[1]==1

    def test_fractional_threshold_weights_and_empty_groups(self):
        x = np.array([-1000., 2., 2., 1000., 2.])
        y = np.array([0, 1, 0, 1, 1])
        groups = np.array([0, 0, 1, 1, 2])
        weights = np.array([[0.2, 0.7, 0., 1.], [1., 0., 0.5, 3.]])
        prepared = prepare_group_threshold_ap(x, y, groups, 4)
        actual = threshold_bootstrap(prepared, weights, batch_size=1).numpy()
        expected = [average_precision_score(y, x, sample_weight=w[groups]) for w in weights]
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)

    def test_invalid_inputs(self):
        for scores, labels in [([], []), ([float('nan')], [0]), ([1.], [2]), ([1., 2.], [0])]:
            with self.assertRaises(ValueError):
                prepare_ap(scores, labels)
        with self.assertRaises(ValueError):
            prepare_ap([1.], [1], [-1], 1)
        prepared = prepare_ap([1.], [1])
        with self.assertRaises(ValueError):
            average_precision(prepared, [-1.])
        stats = prepare_group_threshold_ap([1.], [1], [0], 1)
        with self.assertRaises(ValueError):
            threshold_bootstrap(stats, [[-1.]])

    def test_boolean_score_flags_match_sklearn(self):
        scores = np.array([False, True, True, False, True, False], dtype=bool)
        labels = np.array([True, True, False, False, True, False], dtype=bool)
        groups = np.array([0, 0, 1, 1, 2, 2])
        weights = np.array([[1, 1, 1], [2, 0, 1], [0, 3, 0], [0, 0, 0]])
        point = average_precision(prepare_ap(scores, labels)).item()
        self.assertAlmostEqual(point, average_precision_score(labels, scores), places=14)
        prepared = prepare_group_threshold_ap(scores, labels, groups, 3)
        actual = threshold_bootstrap(prepared, weights).numpy()
        expected = [average_precision_score(labels, scores, sample_weight=w[groups])
                    if w.sum() else 0. for w in weights]
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
        # The established float32 neural-score path preserves original ties.
        floats = scores.astype(np.float32)
        fp = prepare_ap(floats, labels)
        bp = prepare_ap(scores, labels)
        torch.testing.assert_close(fp.tie_end, bp.tie_end)
        torch.testing.assert_close(fp.positive, bp.positive)

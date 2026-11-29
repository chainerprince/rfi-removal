"""Coordinate, rendering and source containment checks without private datasets."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib import colormaps

from cs163_rfi.ai_label_audit import native_path, rendered_power, validate_boxes


class Checks(unittest.TestCase):
    def test_inclusive_edge_and_single_pixel_boxes(self):
        validate_boxes([dict(type='horizontal', box=[0, 0, 4095, 383]),
                        dict(type='vertical', box=[4095, 383, 4095, 383])])
        for box in ([0, 0, 4096, 383], [0, 0, 1, 384], [1, 0, 0, 1],
                    [0., 0, 1, 1], [False, 0, 1, 1]):
            with self.assertRaises(ValueError):
                validate_boxes([dict(type='horizontal', box=box)])
        with self.assertRaises(ValueError):
            validate_boxes([dict(type='unknown', box=[0, 0, 1, 1])])

    def test_render_keeps_native_frequency_order_and_time_horizontal(self):
        power = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
        display = dict(lo=0., hi=2., cmap='inferno')
        cmap = colormaps['inferno']
        low, middle, high = [np.asarray(cmap(x, bytes=True)[:3]) for x in (0., .5, 1.)]
        expected = np.array([[low, high], [middle, middle], [high, low]], dtype=np.uint8)
        np.testing.assert_array_equal(rendered_power(power, display), expected)
        self.assertEqual(rendered_power(power, display).shape, (3, 2, 3))
        with self.assertRaises(ValueError): rendered_power(power, dict(display, hi=-1.))

    def test_source_path_rejects_external_and_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'kit';root.mkdir();inside=root/'frame';inside.write_text('fixture')
            outside=Path(folder)/'other';outside.write_text('fixture')
            self.assertEqual(native_path(root, 'frame'), inside.resolve())
            for name in ('missing', '../other'):
                with self.assertRaises(ValueError): native_path(root, name)
            (root/'alias').symlink_to(outside)
            with self.assertRaises(ValueError): native_path(root, 'alias')


if __name__ == '__main__': unittest.main()

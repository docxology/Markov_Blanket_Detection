"""
Tests for the standalone partition analysis script.
"""

import os
import shutil
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from analyze_partition import _infer_grid_shape, analyze_partition


class TestAnalyzePartition(unittest.TestCase):
    """Tests for the metrics produced by analyze_partition."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _write_data(self, height, width, time_point=0):
        columns = [f'cell_{row}_{col}'
                   for row in range(height) for col in range(width)]
        data = pd.DataFrame(
            np.linspace(0.0, 1.0, height * width).reshape(1, -1),
            columns=columns,
        )
        data.insert(0, 'time', [time_point])
        path = os.path.join(self.temp_dir, 'gridworld_data.csv')
        data.to_csv(path, index=False)
        return path

    def _write_partition_image(self, height=40, width=80):
        image = np.zeros((height, width, 4), dtype=float)
        image[..., 3] = 1.0
        path = os.path.join(self.temp_dir, 'markov_partition_t0.png')
        mpimg.imsave(path, image)
        return path

    def test_infer_grid_shape(self):
        columns = ['time'] + [f'cell_{r}_{c}' for r in range(3) for c in range(4)]
        self.assertEqual(_infer_grid_shape(columns), (3, 4))

    def test_analyze_partition_non_square_grid(self):
        """A non-square grid is reshaped from its columns and empty masks are safe."""
        data_path = self._write_data(3, 4)
        image_path = self._write_partition_image()
        results = analyze_partition(data_path, image_path, 0, self.temp_dir)

        self.assertEqual(results['n_internal'], 0)
        metrics_path = os.path.join(self.temp_dir, 'partition_metrics_t0.txt')
        with open(metrics_path) as stream:
            metrics = stream.read()
        self.assertIn('F1 Score: 0.00%', metrics)
        self.assertNotIn('if both > 0 else 0', metrics)
        self.assertIn('0.00% of internal', metrics)


if __name__ == '__main__':
    unittest.main()

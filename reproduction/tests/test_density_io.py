"""Verify that the 2D NumPy interchange format keeps its sign and axis order."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ndr.io.density import read_legacy_density
from ndr.io.fields import save_densities


class DensityIO(unittest.TestCase):
    def test_neural_and_voxel_exports_use_the_same_image_layout(self):
        x_first = np.array([[.1, .2], [.3, .4], [.5, .6]], dtype=np.float32)
        expected = np.array([[.1, .3, .5], [.2, .4, .6]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as output:
            save_densities(
                torch.from_numpy(x_first).view(1, 3, 2, 1), (3, 2),
                "neural", save=True, prediciton=True, path=output + "/",
            )
            save_densities(
                x_first.reshape(-1), (3, 2), "voxel",
                save=True, prediciton=False, path=output + "/",
            )
            for name in ("neural_pred.npy", "voxel_gt.npy"):
                with self.subTest(export=name):
                    path = Path(output) / name
                    np.testing.assert_array_equal(np.load(path, allow_pickle=False), -expected)
                    positive = read_legacy_density(path)
                    self.assertEqual(positive.dtype, x_first.dtype)
                    np.testing.assert_array_equal(positive, expected)

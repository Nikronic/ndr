"""Verify tensor and checkpoint behavior without importing VoxelFEM."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from ndr import sample
from ndr.geometry import coordinate_domain, get_mgrid
from ndr.models import MLP
from ndr.models.functional import fourier_features


REFERENCE = Path(__file__).resolve().parents[1] / "reference"


class FrozenSampling(unittest.TestCase):
    def test_fourier_projection_and_checkpoint_keys(self):
        coords = torch.tensor([[.25, .75], [.5, .25]])
        frequencies = torch.tensor([[1., 2.], [3., 4.]])
        phase = (2. * math.pi * coords) @ frequencies.T
        torch.testing.assert_allclose(
            fourier_features(coords, frequencies),
            torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1),
            atol=0, rtol=0,
        )
        model = MLP(n_neurons=8, embedding_size=2, device="cpu")
        self.assertIn("B", dict(model.named_buffers()))
        self.assertNotIn("B", model.state_dict())

    def test_rectangular_grid_keeps_the_legacy_order(self):
        grid = (3, 2)
        coordinates = get_mgrid(grid, coordinate_domain(grid), flatten=False).numpy()
        np.testing.assert_allclose(coordinates[:, 0, 0], [1 / 6, .5, 5 / 6], atol=1e-7)
        np.testing.assert_allclose(coordinates[0, :, 1], [.25, .75], atol=1e-7)

    def test_frozen_figure2_and_figure4_checkpoints(self):
        before = sys.modules.get("pyVoxelFEM")
        for stem, grid in (("figure2", (300, 100)), ("figure4-450x150-logged", (450, 150))):
            with np.load(REFERENCE / f"{stem}-fields.npz", allow_pickle=False) as archive:
                for run in archive.files:
                    with self.subTest(run=run):
                        field = sample(REFERENCE / "checkpoints" / f"{run}.pt", grid)
                        self.assertEqual(field.shape, grid[::-1])
                        saved = archive[run]
                        self.assertLess(float(np.mean(np.abs(field - saved))), 2e-5)
                        # The legacy CPU sampler differs from the CUDA sigma 4
                        # archive by about 2.2e-6 in mean density.
                        np.testing.assert_allclose(field.mean(), saved.mean(), atol=3e-6, rtol=0)
        self.assertIs(sys.modules.get("pyVoxelFEM"), before)

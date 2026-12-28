"""Verify the compliance convention and volume policy with no native solve."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ndr.fem.compliance import VoxelFEMFunction, compute_binary_compliance_loss
from ndr.constraints import VolumeConstraint
from ndr.constraints.functional import projection_filter_with_constrained_mean
from ndr.filters import ProjectionFilter
from ndr.models.initialization import init_homogeneous_


class ComplianceOperations(unittest.TestCase):
    def test_autograd_reports_full_compliance_and_keeps_native_gradient(self):
        problem = Mock()
        problem.evaluateObjective.return_value = 7.
        problem.evaluateObjectiveGradient.return_value = np.array([-1., -2.])
        density = torch.tensor([.3, .4], requires_grad=True)

        compliance = VoxelFEMFunction.apply(density, problem)
        self.assertEqual(compliance.item(), 14.)
        (3 * compliance).backward()
        np.testing.assert_array_equal(density.grad.numpy(), [-3., -6.])
        sent = problem.setVars.call_args[0][0]
        self.assertEqual(sent.dtype, np.float64)
        np.testing.assert_array_equal(sent, density.detach().numpy())

    def test_binary_scoring_restores_density_when_evaluation_fails(self):
        original = np.array([.3, .5, .7])
        problem = Mock()
        problem.getVars.return_value = original
        problem.evaluateObjective.side_effect = RuntimeError("evaluation failed")
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            compute_binary_compliance_loss(original, None, problem)
        calls = problem.setVars.call_args_list
        np.testing.assert_array_equal(calls[0][0][0], [0., 0., 1.])
        self.assertIs(calls[1][0][0], original)

    def test_volume_policy_uses_the_archived_soft_penalty_formula(self):
        density = torch.tensor([.55, .6])
        target = torch.tensor([.3])
        compliance = torch.tensor(693.)
        cap = 1500.
        policy = VolumeConstraint("maxed_barrier", target, cap)
        observed = policy.training_loss(compliance, density, Mock())
        volume = torch.zeros_like(target).fill_(density.mean())
        penalty = torch.maximum(-torch.log(1 + target + 1e-7 - volume), torch.zeros_like(target))
        expected = compliance + penalty * torch.clamp_max(compliance / penalty, cap)
        torch.testing.assert_allclose(observed, expected, rtol=0, atol=0)

    def test_constrained_projection_uses_a_default_filter_when_omitted(self):
        logits = torch.tensor([-1., 1.])
        target = torch.tensor([.4])
        observed = projection_filter_with_constrained_mean(logits, target)
        expected = projection_filter_with_constrained_mean(
            logits, target, ProjectionFilter(beta=1, device=logits.device),
        )
        torch.testing.assert_allclose(observed, expected, rtol=0, atol=0)
        torch.testing.assert_allclose(observed.mean().reshape_as(target), target)

    def test_initialization_retains_the_legacy_layer_selection(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1))
        with patch("torch.nn.init.normal_") as normal, patch("torch.nn.init.constant_") as constant:
            init_homogeneous_(model, .3)
        normal.assert_called_once_with(model[-1].weight, 0., .0001)
        constant.assert_called_once_with(model[-1].bias, .3)

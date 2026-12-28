"""Volume policy and its state for a single ENDR run."""

import torch

from ..filters import ProjectionFilter

from .functional import is_hard_volume_constraint, satisfy_volume_constraint


class VolumeConstraint:
    """Apply the legacy hard constraint or add the configured soft penalty."""

    def __init__(self, method, target, penalty_cap):
        self.method = method
        self.target = target
        self.penalty_cap = penalty_cap
        self.hard = is_hard_volume_constraint(method)
        self.projection = ProjectionFilter(beta=1, normalized=True, device=target.device)

    def physical_density(self, density):
        if self.hard:
            return satisfy_volume_constraint(
                density=density, max_volume=self.target, mode=self.method,
                projection=self.projection,
            )
        return density.clamp(0., 1.)

    def training_loss(self, compliance, density, log):
        if self.hard:
            return compliance
        if self.penalty_cap is None:
            initial_volume_loss = -torch.log1p(self.target - density.detach().mean()).item()
            if initial_volume_loss <= 0:
                raise ValueError("The paper volume cap requires a positive initial volume loss")
            self.penalty_cap = compliance.detach().item() / (3.0 * initial_volume_loss)
            log(f"Initial volume penalty cap: {self.penalty_cap:.6f}\n")
        return compliance + satisfy_volume_constraint(
            density=density, max_volume=self.target, compliance_loss=compliance,
            scaler_mode="clip", constant=self.penalty_cap, mode=self.method,
        )

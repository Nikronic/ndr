"""Integration with the bundled FEM backend."""

from .compliance import VoxelFEMFunction
from .solver import create_compliance_problem

__all__ = ["VoxelFEMFunction", "create_compliance_problem"]

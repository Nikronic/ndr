"""Reassemble the Figure 10 density-space OC experiment from the bundled components."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ndr.models.initialization import init_homogeneous_
from ndr.geometry import cell_center_domain, get_mgrid
from ndr.fem.solver import prepare_bindings
from ndr.problems import problem_path, resolve_asset

prepare_bindings()
import pyVoxelFEM
from ipopt_helpers import initializeTensorProductSimulator
from ndr.models import MLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--mse-steps", type=int, required=True)
    parser.add_argument("--outer-steps", type=int, default=300)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--height", type=int, default=30)
    args = parser.parse_args()
    grid = (3 * args.height, args.height)
    config = json.loads(problem_path("2d/mbb_beam.json").read_text())
    volume = config["maxVolume"][0]
    torch.manual_seed(config["seed"])
    model = MLP(in_features=2, n_neurons=128, n_layers=4, embedding_size=256,
                scale=args.sigma, output_act=torch.nn.Sigmoid()).to(args.device)
    model.B = model.B.to(args.device)
    init_homogeneous_(model, float(np.log(volume / (1 - volume))))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    coords = get_mgrid(grid, cell_center_domain(grid)).to(args.device)

    simulator = initializeTensorProductSimulator(
        config["orderFEM"], config["domainCorners"], grid, volume,
        config["E0"], config["Emin"], config["SIMPExponent"],
        str(resolve_asset(config["MATERIAL_PATH"])), str(resolve_asset(config["BC_PATH"])),
    )
    objective = pyVoxelFEM.ComplianceObjective(simulator)
    constraint = pyVoxelFEM.TotalVolumeConstraint(volume)
    problem = pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, [constraint], [])
    oc = pyVoxelFEM.OCOptimizer(problem)
    loss = torch.nn.MSELoss()
    output = ROOT / "reproduction" / "results"
    output.mkdir(parents=True, exist_ok=True)
    run_id = f"fig10-mbb-{grid[0]}x{grid[1]}-s{args.sigma:g}-mse{args.mse_steps}"

    def get_density():
        return model(coords).detach().reshape(-1).cpu().numpy().astype(np.float64)

    with (output / f"{run_id}.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["outer_iteration", "compliance", "volume", "mse_to_oc_target"])
        for step in range(1, args.outer_steps + 1):
            problem.setVars(get_density())
            oc.step()
            target = torch.tensor(problem.getVars(), dtype=torch.float32, device=args.device).reshape(-1, 1)
            for _ in range(args.mse_steps):
                optimizer.zero_grad()
                loss(model(coords), target).backward()
                optimizer.step()

            density = get_density()
            problem.setVars(density)
            compliance = 2 * problem.evaluateObjective()
            with torch.no_grad():
                final_mse = loss(model(coords), target).item()
            writer.writerow([step, compliance, density.mean(), final_mse])
            if step % 25 == 0:
                stream.flush()
                print(f"{run_id}, step {step}, J={compliance:.6f}, V={density.mean():.7f}", file=sys.stderr)

    binary = (density > 0.5).astype(np.float64)
    problem.setVars(binary)
    binary_compliance = 2 * problem.evaluateObjective()
    np.savez_compressed(output / f"{run_id}.npz", density=density.reshape(grid).T,
                        compliance=compliance, binary_compliance=binary_compliance)
    print(f"{run_id}, final J={compliance:.6f}, binary J={binary_compliance:.6f}, "
          f"V={density.mean():.7f}, binary V={binary.mean():.7f}", file=sys.stderr)


if __name__ == "__main__":
    main()

"""Train a new 2D design with editable grid, scale, and material fraction."""

from pathlib import Path

from ndr import ENDRConfig, train


GRID = (300, 100)
SIGMA = 6
VOLUME = 0.30
OUTPUT_DIR = Path("logs")


def main():
    config = ENDRConfig(
        problem=Path("2d/mbb_beam.json"),
        grid=GRID,
        sigma=SIGMA,
        volume=VOLUME,
        device="cuda",
        iterations=5000,
        learning_rate=1e-5,
        width=256,
        layers=4,
        embedding_size=1024,
        multigrid_levels=0,
        checkpoint_count=1,
        volume_cap=1500,
    )
    result = train(config, OUTPUT_DIR)
    print(f"Preview: {result.preview}")
    print(f"Result manifest: {result.manifest}")


if __name__ == "__main__":
    main()

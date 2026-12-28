"""Verify the six paper-grid Figure 4 runs and save cleanup reference fixtures."""

if __package__:
    from .paper_checks import verify
else:
    from paper_checks import verify


ARCHIVED_WIDTH = 450
PAPER_PANELS = (
    ((450, 6, 286.9), (600, 6, 287.9), (750, 6, 287.8)),
    ((450, 2, 304.2), (600, 2, 304.7), (750, 2, 305.3)),
)


if __name__ == "__main__":
    verify(4, "MBB mesh comparison", PAPER_PANELS)

"""Verify the six paper-grid Figure 2 runs and save cleanup reference fixtures."""

if __package__:
    from .paper_checks import verify
else:
    from paper_checks import verify


PAPER_COMPLIANCE = {2: 304.2, 4: 290.9, 5: 288.9, 6: 285.7, 7: 290.5, 13: 284.5}


def main():
    verify(
        2, "MBB frequency sweep · 300 × 100",
        [[(300, sigma, PAPER_COMPLIANCE[sigma]) for sigma in row]
         for row in ((2, 4, 5), (6, 7, 13))],
    )


if __name__ == "__main__":
    main()

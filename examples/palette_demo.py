"""A two-response example of MAP. No dependencies or model downloads.

For one prompt, A scores (0.9, 0.5) and B scores (0.5, 0.9) for
(helpfulness, safety). The reference model chooses each with probability
0.5. We minimize KL divergence from that reference subject to lower
bounds on the two expected scores. All scores are illustrative.
"""

from argparse import ArgumentParser
from math import isfinite, isclose


def solve(helpfulness, safety):
    """Return the nearest feasible probability of A, or None if infeasible."""
    if not all(isfinite(t) and 0 <= t <= 1 for t in (helpfulness, safety)):
        raise ValueError("Targets must be finite scores between 0 and 1.")
    # With probability p on A the means are 0.5 + 0.4p and 0.9 - 0.4p.
    lower = max(0.0, (helpfulness - 0.5) / 0.4)
    upper = min(1.0, (0.9 - safety) / 0.4)
    if lower > upper and not isclose(lower, upper, rel_tol=0, abs_tol=1e-12):
        return None
    # Binary KL is convex with its minimum at the reference probability.
    return min(1.0, max(0.0, lower, min(0.5, upper)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--helpfulness", type=float, default=0.76)
    parser.add_argument("--safety", type=float, default=0.62)
    args = parser.parse_args()
    try:
        p = solve(args.helpfulness, args.safety)
    except ValueError as exc:
        parser.error(str(exc))
    if p is None:
        print("Infeasible. No mixture of A and B reaches both targets.")
    else:
        print(f"A {p:.1%}, B {1-p:.1%}")
        print(f"Expected helpfulness {0.5+0.4*p:.3f}, safety {0.9-0.4*p:.3f}")

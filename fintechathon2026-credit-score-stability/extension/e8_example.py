"""Seven synthetic accounts with a Pareto point missed by every linear price."""
import numpy as np

from e8_frontier import ONE, frontier, support


def example():
    # Integer percentages. A tie at the third position goes to the lower index.
    old, first, second = np.array([
        [45, 45, 54, 54, 52, 55, 51],
        [45, 54, 53, 45, 47, 50, 52],
        [46, 51, 50, 46, 52, 50, 47],
    ], dtype=np.int64) * (ONE//100)
    g0 = np.array([0, 1, 0, 1, 1, 1, 0], dtype=bool)
    g1 = np.array([1, 1, 0, 1, 0, 0, 0], dtype=bool)
    top = [np.argsort(np.argsort(-x, kind="stable")) < 3 for x in (first, second)]
    curve = frontier(old, first, second, g0, g1, *top, np.arange(7), ONE//100)
    assert curve == [(1, 4), (2, 3), (3, 1)]
    assert support(curve, 2, 3)[0] == "unsupported"
    for e, u in curve:
        print(e, "exceptions,", u, "ungated edits:", support(curve, e, u))


if __name__ == "__main__":
    example()

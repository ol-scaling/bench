"""The byte counts at which a run is logged. They are the same for every run on a dataset, so two runs compare point
for point, and they do not depend on where a run stops, so a longer run's log starts with a shorter one's.

There are 20 per factor of ten: point k is 10^(k/20), rounded down to a whole number of bytes. That gives every byte
count up to 10 (the first points round to the same numbers; repeats are dropped), then steps of about 12%, with every
power of ten among them. The points are computed in whole numbers, so they are the same on every machine.
"""
PER_DECADE: int = 20


def root(x: int) -> int:
    """The PER_DECADE-th root of the whole number x, rounded down: exact, a float's guess corrected in whole numbers."""
    n = round(x ** (1 / PER_DECADE))
    while n ** PER_DECADE > x:
        n -= 1
    while (n + 1) ** PER_DECADE <= x:
        n += 1
    return n


def log_points(rungs: list[int]) -> list[int]:
    """The log points of a dataset, in order, up to its last rung. rungs: the byte counts of its rungs; each is a log
    point, whether or not it is a power of ten."""
    points, k = set(rungs), 0
    while root(10 ** k) <= max(rungs):
        points.add(root(10 ** k))
        k += 1
    return sorted(points)

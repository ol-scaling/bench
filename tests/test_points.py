"""The log points: 20 per factor of ten, exact, every rung among them, and the same however far a dataset goes."""
from harness.points import PER_DECADE, log_points, root

ENWIK9 = [10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]


def test_root_is_exact():
    for k in range(200):
        n = root(10 ** k)
        assert n ** PER_DECADE <= 10 ** k < (n + 1) ** PER_DECADE


def test_points_start_at_one_byte_and_rise():
    p = log_points(ENWIK9)
    assert p[:12] == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14]              # 10^(k/20) rounded down, repeats dropped
    assert all(a < b for a, b in zip(p, p[1:]))
    assert p[-1] == 10 ** 9


def test_twenty_points_per_factor_of_ten():
    p = log_points(ENWIK9)
    for d in range(2, 9):                                                  # from 100 bytes on, no two points coincide
        assert sum(10 ** d < x <= 10 ** (d + 1) for x in p) == PER_DECADE
    assert all(b / a < 1.13 for a, b in zip(p, p[1:]) if a >= 100)         # steps of about 12%


def test_every_rung_is_a_point():
    assert set(ENWIK9) <= set(log_points(ENWIK9))
    odd = [10 ** 6, 2_200_000_000]                                         # a stream that does not end on a power of ten
    p = log_points(odd)
    assert p[-1] == 2_200_000_000 and 10 ** 6 in p and 10 ** 9 in p


def test_a_longer_dataset_keeps_the_points_of_a_shorter_one():
    short, long = log_points([10 ** 6]), log_points(ENWIK9)
    assert long[:len(short)] == short

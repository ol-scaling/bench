"""The harness counts a submission's FLOPs on a sample of blocks and holds the count against what it reports."""
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from harness import flops
from tests.test_run import events, fresh, go, log, world                   # noqa: F401  (world is a fixture)


def count(f) -> int:                                                       # type: ignore[no-untyped-def]
    with flops.Counter() as counter:
        f()
    return counter.total


def test_a_matrix_product_counts_two_per_multiplication_and_addition():
    a, b = torch.randn(10, 20), torch.randn(20, 30)
    assert count(lambda: a @ b) == 2 * 10 * 20 * 30


def test_the_backward_pass_is_counted():
    layer, x = torch.nn.Linear(20, 30, bias=False), torch.randn(7, 20)
    forward = 2 * 7 * 20 * 30
    assert count(lambda: layer(x)) == forward
    assert count(lambda: layer(x).sum().backward()) >= 2 * forward         # and the gradient of the weights


def test_attention_counts_its_two_products():
    q = torch.randn(1, 4, 8, 16)                                           # 4 heads, 8 places, 16 wide
    assert count(lambda: F.scaled_dot_product_attention(q, q, q, is_causal=True)) >= 2 * (2 * 4 * 8 * 8 * 16)


def test_other_arithmetic_counts_one_per_element_and_views_nothing():
    x = torch.randn(7, 5, 20)
    assert count(lambda: x.transpose(0, 1)[3:]) == 0 and count(lambda: x.reshape(35, 20).unsqueeze(0)) == 0
    assert count(lambda: x + x) == 700 and count(lambda: x.sum()) == 700
    assert count(lambda: torch.nn.Embedding(256, 64)(torch.zeros(8, dtype=torch.long))) >= 8 * 64


def test_each_factor_of_ten_has_its_blocks_counted_at_random():
    sampler = flops.Sampler()
    chosen = [b for b in range(10_000) if sampler.counts(b)]
    assert chosen[:10] == list(range(10))                                  # the first ten blocks, all of them
    assert [sum(low <= b < 10 * low for b in chosen) for low in (10, 100, 1000)] == [16, 16, 16]
    assert chosen != [b for b in range(10_000) if (again := flops.Sampler()).counts(b) or again is None]


def test_a_run_carried_on_counts_its_share_of_what_is_left():
    sampler = flops.Sampler()
    assert sum(sampler.counts(b) for b in range(550, 1000)) == 8           # half of the hundred to the thousand


def test_the_estimate_weights_each_factor_of_ten_by_its_bytes():
    block = 1024
    counted = [(0, 1024, 1024 * 100), (1024, 2048, 1024 * 10), (20 * 1024, 21 * 1024, 1024 * 1)]
    assert flops.estimate(counted, 1024, block) == 100.0
    assert flops.estimate(counted, 10 * 1024, block) == pytest.approx((100 * 1 + 10 * 9) / 10)
    assert flops.estimate(counted, 100 * 1024, block) == pytest.approx((100 * 1 + 10 * 9 + 1 * 90) / 100)
    assert flops.estimate([], 1024, block) is None


def counted_lines(run_dir: Path) -> list[dict]:
    return [e['counted'] for e in events(run_dir) if 'counted' in e]


def test_a_run_counts_only_when_asked(world: tuple[Path, Path, Path]):
    assert counted_lines(go(world, end=6000)) == []


def test_a_run_logs_what_was_counted_and_its_scores_are_the_same(world: tuple[Path, Path, Path],
                                                                 capsys: pytest.CaptureFixture[str]):
    d = go(world, end=6000, count_flops=True)
    lines = counted_lines(d)
    assert [(c['from'], c['to']) for c in lines] == [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096),
                                                     (4096, 5120), (5120, 6000)]
    assert all(1000 < c['flops'] / (c['to'] - c['from']) < 1500 for c in lines)
    assert 'FLOPs per byte: reported 1300, counted 1' in capsys.readouterr().err
    assert log(go(fresh(world, 'uncounted'), end=6000)) == log(d)          # counting changes no number


def test_what_is_in_the_log_already_is_not_counted_again(world: tuple[Path, Path, Path]):
    d = go(world, end=3000, count_flops=True)
    before = counted_lines(d)
    go(world, end=3000, replay=True, count_flops=True)
    assert counted_lines(d) == before
    go(world, end=6000, count_flops=True)
    assert [c['from'] for c in counted_lines(d)] == [0, 1024, 2048, 3072, 4096, 5120]


def test_a_run_that_reports_far_too_little_is_stopped(world: tuple[Path, Path, Path]):
    code = (world[0] / 'algorithm.py').read_text().replace('flops_per_byte=1300.0', 'flops_per_byte=300.0')
    (world[0] / 'algorithm.py').write_text(code)
    with pytest.raises(SystemExit, match='reports 300 FLOPs per byte and the harness counted 1.*8 blocks'):
        go(world, end=10_000, count_flops=True)
    assert log(go(fresh(world, 'short'), end=7000, count_flops=True))[-1]['bytes'] > 6000      # too few to judge by
    assert log(go(fresh(world, 'unasked'), end=10_000))[-1]['bytes'] == 10_000                 # and not asked

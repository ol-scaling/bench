"""The loop scores honestly: every byte once, before it is learned from, at exact byte counts whatever the update."""
import math
import pytest
import torch
from torch import Tensor
from harness.api import Algorithm, Cost, Line
from harness.loop import bits, run
from harness.points import log_points


class Uniform:
    """Predicts every byte equally likely, n bytes an update; records what it was called with."""
    def __init__(self, n: int) -> None:
        self.n: int = n
        self.calls: list[tuple[str, Tensor]] = []

    def next_n(self) -> int:
        return self.n

    def predict(self, x: Tensor) -> Tensor:
        self.calls.append(('predict', x.clone()))
        return torch.zeros(len(x), 256)

    def learn(self, y: Tensor) -> None:
        self.calls.append(('learn', y.clone()))

    def cost(self) -> Cost:
        return Cost(flops_per_update=100.0 * self.n)


class Counts:
    """Learns how often each byte follows each byte, an update at a time: its predictions change as it learns."""
    def __init__(self, n: int) -> None:
        self.n: int = n
        self.table: Tensor = torch.ones(256, 256, dtype=torch.float64)

    def next_n(self) -> int:
        return self.n

    def predict(self, x: Tensor) -> Tensor:
        self.x = x
        return self.table[x].log()

    def learn(self, y: Tensor) -> None:
        self.table.index_put_((self.x, y), torch.ones(len(y), dtype=torch.float64), accumulate=True)

    def cost(self) -> Cost:
        return Cost(flops_per_update=1.0)


def stream(length: int, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 4, (length,), generator=g, dtype=torch.uint8)  # four symbols: something to learn


def lines(algo: Algorithm, data: Tensor, points: list[int]) -> list[Line]:
    out: list[Line] = []
    run(algo, data, points, out.append)
    return out


@pytest.mark.parametrize('n', [1, 7, 64, 1000])
def test_a_line_at_every_point_at_its_exact_byte(n):
    data, points = stream(5000), log_points([5000])
    out = lines(Uniform(n), data, points)
    assert [l['bytes'] for l in out] == points                             # the last one the end, inside an update
    assert all(l['bits'] == pytest.approx(8.0 * l['bytes']) for l in out)  # 8 bits a byte, the first included


@pytest.mark.parametrize('n', [1, 7, 64])
def test_predict_sees_only_the_bytes_before_and_learn_gets_them_after(n):
    data = stream(300)
    algo = Uniform(n)
    lines(algo, data, [300])
    pos = 0
    for (a, x), (b, y) in zip(algo.calls[::2], algo.calls[1::2]):          # predict, then learn, in turn
        assert (a, b) == ('predict', 'learn')
        assert torch.equal(x, data[pos:pos + n].long()) and torch.equal(y, data[pos + 1:pos + n + 1].long())
        pos += n
    full = (300 - 1) // n                                                  # updates that fit before the end
    assert len(algo.calls) == 2 * full + ((300 - 1) % n > 0)               # a last predict if bytes are left over


def test_the_last_update_is_padded_not_learned_from():
    data = stream(10)
    algo = Uniform(4)                                                      # targets 1..4, 5..8, then only byte 9
    out = lines(algo, data, [10])
    kind, x = algo.calls[-1]
    assert kind == 'predict' and x.tolist() == [int(data[8]), int(data[9]), 0, 0]   # the data's bytes, then zeros
    assert out == [dict(bytes=10, bits=pytest.approx(80.0), flops=pytest.approx(2 * 400 + 400 / 4))]


@pytest.mark.parametrize('n', [1, 5, 32])
def test_bits_equal_an_independent_count(n):
    """The same learner driven by the test's own loop, a whole update at a time, gives the bits the harness logs."""
    data = stream(1601)                                                    # 1600 targets: whole updates for each n
    out = lines(Counts(n), data, [1601])
    algo, total, pos = Counts(n), 8.0, 0
    while pos + n + 1 <= len(data):
        x, y = data[pos:pos + n].long(), data[pos + 1:pos + n + 1].long()
        p = torch.softmax(algo.predict(x), -1)
        total += sum(-math.log2(p[i, y[i]]) for i in range(n))
        algo.learn(y)
        pos += n
    assert (len(data) - 1) % n == 0                                        # so the run ends on an update
    assert out[-1]['bits'] == pytest.approx(total, rel=1e-12)
    assert out[-1]['bits'] < 8.0 * 1601 / 2                                # and it learned


def test_a_longer_run_starts_with_a_shorter_one():
    data, points = stream(3000), log_points([3000])
    short, long = lines(Counts(7), data[:1000], points), lines(Counts(7), data, points)
    assert short == long[:len(short)] and short[-1]['bytes'] == 1000       # though the short one ends inside an update


def test_flops_are_counted_by_the_byte():
    out = lines(Uniform(10), stream(100), [1, 6, 11, 12, 100])
    assert [l['flops'] for l in out] == [0, 500, 1000, 1100, 9900]           # 1000 an update of 10 bytes


def test_bits_are_code_lengths():
    logits = torch.log(torch.tensor([[0.5, 0.25, 0.25] + [0.0] * 253] * 2))
    assert bits(logits, torch.tensor([0, 1])).tolist() == pytest.approx([1.0, 2.0])

"""The loop scores honestly: every byte once, its prediction fixed before the byte is given, at exact byte counts."""
import math
import pytest
import torch
from torch import Tensor
from harness import loop
from harness.api import Algorithm, Cost, Line
from harness.loop import Diverged, bits, run
from harness.points import log_points


class Uniform:
    """Predicts every byte equally likely; records what it was called with."""
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def predict(self) -> Tensor:
        self.calls.append(('predict', -1))
        return torch.zeros(256)

    def learn(self, byte: Tensor) -> None:
        assert byte.shape == () and byte.dtype == torch.long
        self.calls.append(('learn', int(byte)))

    def cost(self) -> Cost:
        return Cost(flops_per_byte=100.0)


class Counts:
    """Learns how often each byte follows each byte: its predictions change as it learns."""
    def __init__(self) -> None:
        self.table: Tensor = torch.ones(256, 256, dtype=torch.float64)
        self.last: int = 0

    def predict(self) -> Tensor:
        return self.table[self.last].log()

    def learn(self, byte: Tensor) -> None:
        self.table[self.last, byte] += 1
        self.last = int(byte)

    def cost(self) -> Cost:
        return Cost(flops_per_byte=1.0)


class Reuses(Counts):
    """Counts, returning the same tensor every time and overwriting it in learn with the answer just given: scored
    late, every prediction would look perfect."""
    def __init__(self) -> None:
        super().__init__()
        self.out: Tensor = torch.zeros(256, dtype=torch.float64)

    def predict(self) -> Tensor:
        return self.out.copy_(super().predict())

    def learn(self, byte: Tensor) -> None:
        super().learn(byte)
        self.out.fill_(-100.0)[byte] = 100.0


def stream(length: int, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 4, (length,), generator=g, dtype=torch.uint8)  # four symbols: something to learn


def lines(algo: Algorithm, data: Tensor, points: list[int]) -> list[Line]:
    out: list[Line] = []
    run(algo, data, points, out.append)
    return out


def own_count(data: Tensor) -> float:
    """The bits of Counts over data, by the test's own loop."""
    algo, total = Counts(), 0.0
    for byte in data.long():
        total += -math.log2(torch.softmax(algo.predict(), -1)[byte])
        algo.learn(byte)
    return total


@pytest.mark.parametrize('length', [1, 1023, 1024, 1025, 5000])            # around the block the harness scores by
def test_a_line_at_every_point_at_its_exact_byte(length: int):
    points = log_points([length])
    out = lines(Uniform(), stream(length), points)
    assert [l['bytes'] for l in out] == points and points[-1] == length
    assert all(l['bits'] == pytest.approx(8.0 * l['bytes']) for l in out)  # 8 bits a byte, the first included


def test_each_byte_is_predicted_then_given_in_order():
    data = stream(300)
    algo = Uniform()
    lines(algo, data, [300])
    assert [kind for kind, _ in algo.calls] == ['predict', 'learn'] * 300
    assert [byte for kind, byte in algo.calls if kind == 'learn'] == data.tolist()


@pytest.mark.parametrize('length', [500, 3000])
def test_bits_equal_an_independent_count(length: int):
    data = stream(length)
    out = lines(Counts(), data, [length])
    assert out[-1]['bits'] == pytest.approx(own_count(data), rel=1e-12)
    assert out[-1]['bits'] < 0.6 * 8.0 * length                            # and it learned


def test_a_prediction_is_fixed_when_it_is_made():
    """A submission that reuses its output, and writes the answer into it afterwards, is scored on what it predicted."""
    data = stream(2000)
    assert lines(Reuses(), data, [2000])[-1]['bits'] == pytest.approx(own_count(data), rel=1e-12)


def test_a_longer_run_starts_with_a_shorter_one():
    data, points = stream(3000), log_points([3000])
    short, long = lines(Counts(), data[:1000], points), lines(Counts(), data, points)
    assert short == long[:len(short)] and short[-1]['bytes'] == 1000


def test_a_run_carried_on_gives_the_same_log_exactly():
    """Stopped at the end of a block and carried on with the bits so far: the lines of a run that never stopped."""
    data, points = stream(5000), log_points([5000])
    whole = lines(Counts(), data, points)
    algo, first, at = Counts(), [], []
    run(algo, data[:2048], points, first.append, after_block=lambda done, total: at.append((done, total)))
    assert [done for done, _ in at] == [1024, 2048]
    rest: list[Line] = []
    run(algo, data, points, rest.append, done=2048, total=at[-1][1])
    assert first + rest == whole
    with pytest.raises(ValueError, match='multiple of 1024'):
        run(Counts(), data, points, rest.append, done=1000)


def test_the_block_does_not_change_the_log(monkeypatch: pytest.MonkeyPatch):
    data, points = stream(700), log_points([700])
    whole = lines(Counts(), data, points)
    monkeypatch.setattr(loop, 'BLOCK', 7)
    assert lines(Counts(), data, points) == [dict(l, bits=pytest.approx(l['bits'], rel=1e-12)) for l in whole]


def test_flops_are_the_reported_cost_times_the_bytes():
    out = lines(Uniform(), stream(100), [1, 6, 100])
    assert [l['flops'] for l in out] == [100.0, 600.0, 10000.0]


@pytest.mark.parametrize('shape', [(), (1, 256), (255,)])
def test_a_prediction_of_the_wrong_shape_is_refused(shape: tuple[int, ...]):
    algo = Uniform()
    algo.predict = lambda: torch.zeros(shape)                              # type: ignore[method-assign]
    with pytest.raises(ValueError, match='shape'):
        lines(algo, stream(10), [10])


def test_bits_are_code_lengths():
    logits = torch.log(torch.tensor([[0.5, 0.25, 0.25] + [0.0] * 253] * 2))
    assert bits(logits, torch.tensor([0, 1])).tolist() == pytest.approx([1.0, 2.0])


class Breaks(Counts):
    """Counts, until it has learned `at` bytes: from then on its predictions are `bad` (not a number, or a certain
    wrong answer, whose code length is infinite)."""
    def __init__(self, at: int, bad: float) -> None:
        super().__init__()
        self.at, self.bad, self.seen = at, bad, 0

    def predict(self) -> Tensor:
        if self.seen < self.at:
            return super().predict()
        out = torch.full((256,), self.bad, dtype=torch.float64)
        out[255] = 0.0                                                     # the stream never has this byte
        return out

    def learn(self, byte: Tensor) -> None:
        self.seen += 1
        super().learn(byte)


@pytest.mark.parametrize('bad', [float('nan'), float('-inf')])
def test_a_code_length_that_is_not_finite_stops_the_run_there(bad: float) -> None:
    data = stream(3000)
    out: list[Line] = []
    blocks: list[int] = []
    with pytest.raises(Diverged) as stop:
        run(Breaks(1500, bad), data, [1000, 1500, 1501, 2000], out.append, after_block=lambda at, _: blocks.append(at))
    assert stop.value.bytes == 1500                                        # scored before it
    assert [line['bytes'] for line in out] == [1000, 1500]                 # the points up to it, and none after
    assert out == lines(Counts(), data[:1500], [1000, 1500])               # and they are a sound run's
    assert blocks == [1024]                                                # not the block it broke in

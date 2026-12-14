"""The loop for a submission that works in tokens: each token scored before it is given, the bytes all counted once."""
import math
from typing import Optional
import pytest
import torch
from torch import Tensor
from harness.api import Algorithm, Cost, Line
from harness.loop import Diverged, run
from harness.points import log_points
from harness.vocabulary import Change, Vocabulary
from tests.test_loop import Counts, stream

SIZE: int = 300
Changes = Optional[list[Change]]


class Pairs:
    """Counts how often each token follows each token, and makes a token of two that have come one after the other
    `often` times, while there is room. It keeps its own list of what its tokens stand for."""
    vocabulary: int = SIZE

    def __init__(self, often: int = 3) -> None:
        self.often: int = often
        self.table: Tensor = torch.ones(SIZE, SIZE, dtype=torch.float64)
        self.pieces: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
        self.met: dict[tuple[int, int], int] = {}
        self.last: int = 0
        self.given: list[int] = []

    def predict(self) -> Tensor:
        return self.table[self.last].log()

    def learn(self, token: Tensor) -> Changes:
        assert token.shape == () and token.dtype == torch.long
        new, pair = int(token), (self.last, int(token))
        self.given.append(new)
        self.table[self.last, new] += 1
        self.met[pair] = self.met.get(pair, 0) + 1
        self.last = new
        whole = self.pieces[pair[0]] + self.pieces[pair[1]]
        if self.met[pair] == self.often and len(self.pieces) < SIZE and whole not in self.pieces.values():
            self.pieces[len(self.pieces)] = whole
            return [(len(self.pieces) - 1, whole)]
        return None

    def cost(self) -> Cost:
        return Cost(flops_per_byte=2.0)


class Bytes(Counts):
    """Counts (tests/test_loop.py) said in tokens: the bytes are all the tokens it has."""
    vocabulary: int = 256


def lines(algo: Algorithm, data: Tensor, points: list[int], size: int = SIZE) -> list[Line]:
    out: list[Line] = []
    run(algo, data, points, out.append, vocabulary=Vocabulary(size))
    return out


def own_count(data: Tensor, stops: list[int]) -> tuple[float, list[int]]:
    """The bits of Pairs over data and the tokens it is given, by the test's own loop and its own longest match."""
    algo, total, text, at, given = Pairs(), 0.0, bytes(data.tolist()), 0, []
    known: dict[bytes, int] = {bytes([b]): b for b in range(256)}
    while at < len(text):
        end = min([s for s in stops if s > at] + [(at // 1024 + 1) * 1024, len(text)])
        token, piece = max(((t, p) for p, t in known.items() if text.startswith(p, at) and at + len(p) <= end),
                           key=lambda found: len(found[1]))
        scores = algo.predict()
        scores[[t for t in range(SIZE) if t not in known.values()]] = -math.inf
        total += -math.log2(torch.softmax(scores, -1)[token])
        for t, p in algo.learn(torch.tensor(token)) or []:
            assert p is not None
            known[p] = t
        given.append(token)
        at += len(piece)
    return total, given


def test_an_algorithm_whose_tokens_are_the_bytes_scores_as_it_does_in_bytes():
    data, points = stream(3000), log_points([3000])
    out: list[Line] = []
    run(Counts(), data, points, out.append)
    assert lines(Bytes(), data, points, 256) == [dict(l, bits=pytest.approx(l['bits'], rel=1e-12)) for l in out]


@pytest.mark.parametrize('length', [500, 3000])
def test_bits_equal_an_independent_count_and_tokens_get_longer(length: int):
    data, algo = stream(length), Pairs()
    out = lines(algo, data, [length])
    bits, given = own_count(data, [length])
    assert out[-1]['bits'] == pytest.approx(bits, rel=1e-12) and algo.given == given
    assert len(given) < 0.6 * length and max(given) >= 256                 # it made tokens, and they came
    assert b''.join(algo.pieces[t] for t in given) == bytes(data.tolist())            # the stream, every byte once


@pytest.mark.parametrize('length', [1, 1023, 1024, 1025, 5000])
def test_a_line_at_every_point_at_its_exact_byte(length: int):
    """No token runs over a log point or the end of a block, so each line is the bits of exactly its bytes."""
    data, points = stream(length), log_points([length])
    out = lines(Pairs(), data, points)
    assert [l['bytes'] for l in out] == points and points[-1] == length
    for line in out:
        assert line['bits'] == pytest.approx(own_count(data[:line['bytes']], points)[0], rel=1e-12)
        assert line['flops'] == 2.0 * line['bytes']


def test_tokens_that_stand_for_nothing_are_left_out_of_account():
    """Every token equally likely, of 300: among the 256 there are, 8 bits a byte."""
    algo = Pairs(often=10 ** 9)
    algo.predict = lambda: torch.zeros(SIZE)                               # type: ignore[method-assign]
    assert lines(algo, stream(500), [500])[-1]['bits'] == pytest.approx(8.0 * 500)


def test_a_run_carried_on_gives_the_same_log_exactly():
    data, points = stream(5000), log_points([5000])
    whole = lines(Pairs(), data, points)
    algo, table, first, at = Pairs(), Vocabulary(SIZE), [], []
    run(algo, data[:2048], points, first.append, after_block=lambda done, total: at.append((done, total)),
        vocabulary=table)
    assert [done for done, _ in at] == [1024, 2048]
    kept = Vocabulary(SIZE)
    kept.load_state_dict(table.state_dict())                               # as a checkpoint keeps it
    rest: list[Line] = []
    run(algo, data, points, rest.append, done=2048, total=at[-1][1], vocabulary=kept)
    assert first + rest == whole


def test_a_change_that_cannot_be_made_stops_the_run():
    algo = Pairs()
    algo.learn = lambda token: [(7, b'ab')]                                # type: ignore[method-assign]
    with pytest.raises(ValueError, match='from 256 to 299'):
        lines(algo, stream(10), [10])


@pytest.mark.parametrize('shape', [(), (1, SIZE), (256,)])
def test_a_prediction_of_the_wrong_shape_is_refused(shape: tuple[int, ...]):
    algo = Pairs()
    algo.predict = lambda: torch.zeros(shape)                              # type: ignore[method-assign]
    with pytest.raises(ValueError, match='shape'):
        lines(algo, stream(10), [10])


def test_a_code_length_that_is_not_finite_stops_the_run_there():
    data, algo = stream(3000), Pairs()
    inner = algo.predict
    algo.predict = lambda: inner() if len(algo.given) < 400 else torch.full((SIZE,), math.nan)  # type: ignore
    out: list[Line] = []
    with pytest.raises(Diverged) as stop:
        run(algo, data, [100, 3000], out.append, vocabulary=Vocabulary(SIZE))
    sound = Pairs()
    lines(sound, data, [100, 3000])
    assert stop.value.bytes == len(b''.join(sound.pieces[t] for t in sound.given[:400]))       # the bytes before it
    assert [line['bytes'] for line in out] == [100]

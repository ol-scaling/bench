"""Counting the FLOPs a submission spends, on a sample of the stream, to hold against the figure it reports.

A submission reports its own FLOPs per byte (cost()). When asked to (--count_flops), the harness counts them on some
blocks of the run and keeps the counts in the run's log (its `counted` lines), so the two can be compared by anyone;
a run whose count is far above its report is stopped, from FROM bytes on: the report is an average over a run, and
a run may cost more at its start (tokens not made yet, a warm-up) than it does later. It is a check for now and
then, not part of every run: a
submission's author runs a short stretch with it, and so can anyone who doubts a figure. Where every byte costs the
same, or the cost repeats every so many bytes (a change of the weights every 2048), a stretch that covers a few
rounds settles it: the first ten blocks are all counted. Counting does not change a run's numbers. It makes a block
several times slower, which is why it is a sample.

What is counted (Counter): every operation PyTorch carries out while predict() and learn() run, the backward pass
included, as PyTorch reports them one by one.
    matrix products, convolutions   PyTorch's own formulas (torch.utils.flop_counter): 2 per multiplication and
                                    addition, so 2 m n p for an m x n matrix times an n x p one
    attention                       the same formulas: its two products, scores and mixing
    a matrix times a vector, a dot  2 per multiplication and addition as well (PyTorch has no formula for these)
    a product with a sparse matrix  2 per stored value of the sparse matrix, times the columns of the other
    views (reshape, transpose, ...) nothing: no arithmetic
    picking out, writing in place   1 per element picked out or written, not per element of what it was picked
                                    from: a row of a table looked up or added to costs the row, not the table
    everything else                 1 per element of the largest tensor it reads or writes (of a sparse one, its
                                    stored values): elementwise arithmetic, sums, norms, copies
With a submission's imports limited to PyTorch and modules that only compute, there is no cheap way to do arithmetic
that is not seen here. Python's own arithmetic is not seen; it is too slow to matter.

Which blocks (Sampler): chosen at random, by the machine's own randomness and not the run's seed, so a submission
cannot know them; evenly, so the estimate is fair whatever the submission does when. PER_DECADE blocks in each factor
of ten of the stream, counted in blocks: block 0, blocks 1-9 (all of them), 16 of blocks 10-99, 16 of 100-999, ...
A run of 100 MB has about 75 of its 97,657 blocks counted.

The estimate (estimate): each factor of ten's FLOPs per byte, from its counted blocks, weighted by its bytes.
"""
import math
import random
from typing import Any, Optional
import torch
from torch import Tensor
from torch.utils import flop_counter
from torch.utils._python_dispatch import TorchDispatchMode
from harness.api import Algorithm, Cost
from harness.vocabulary import Change

PER_DECADE: int = 16                                                       # blocks counted per factor of ten
TOLERANCE: float = 1.5                                                     # counted / reported above this stops a run
FROM: int = 1_000_000                                                      # bytes before a run can be stopped
FREE: frozenset[str] = frozenset({'_unsafe_view', 'reshape', '_reshape_alias', 'alias', 'detach', 'detach_',
                                  'contiguous', 'lift_fresh', 'requires_grad_', 'size', 'dim', 'numel'})


VECTOR: frozenset[str] = frozenset({'mv', 'addmv', 'dot', 'vdot'})         # products PyTorch has no formula for
PRODUCTS: frozenset[str] = VECTOR | {'mm', 'addmm', 'matmul', 'bmm', '_sparse_mm', '_sparse_addmm'}
PICKS: frozenset[str] = frozenset({'embedding', 'index', 'index_select', 'gather', 'take', 'take_along_dim'})
WRITES: frozenset[str] = frozenset({'index_add_', 'index_put_', 'index_copy_', 'index_fill_', 'scatter_',
                                    'scatter_add_', 'scatter_reduce_', 'put_'})     # in place: the rest is untouched


def tensors(value: Any) -> list[Tensor]:
    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in tensors(v)]
    return []


def sparse(t: Tensor) -> bool:
    return t.layout != torch.strided


def size(t: Tensor) -> int:
    """The numbers a tensor holds: its elements, or of a sparse one its stored values."""
    return int(t._nnz()) if sparse(t) else t.numel()


def cost(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> int:
    """The FLOPs of one operation PyTorch carried out."""
    name = func._schema.name.split('::')[-1]
    given = tensors(args) + tensors(list(kwargs.values()))
    if name in PRODUCTS and any(sparse(t) for t in given):                 # each stored value meets a row of the other
        columns = max((t.shape[-1] for t in given if not sparse(t) and t.dim() == 2), default=1)
        return 2 * sum(size(t) for t in given if sparse(t)) * columns
    if name in VECTOR:                                                     # the matrix, or of two vectors the one
        return 2 * max(t.numel() for t in given)
    if name in PICKS:
        return max((t.numel() for t in tensors(out)), default=0)
    if name in WRITES:                                                     # what is written, not what it is written to
        return max((t.numel() for t in tensors(args[1:]) + tensors(list(kwargs.values()))), default=0)
    if func._overloadpacket in flop_counter.flop_registry:
        return int(flop_counter.flop_registry[func._overloadpacket](*args, **kwargs, out_val=out))
    if 'scaled_dot_product' in name:
        shapes = [tuple(t.shape) for t in tensors(args)]
        if 'backward' in name:                                             # grad, query, key, value
            return int(flop_counter.sdpa_backward_flop_count(*shapes[:4]))
        return int(flop_counter.sdpa_flop_count(*shapes[:3]))              # query, key, value
    if func.is_view or name in FREE:
        return 0
    return max((size(t) for t in given + tensors(out)), default=0)


class Counter(TorchDispatchMode):
    """Adds up the FLOPs of every operation carried out inside it."""
    def __init__(self) -> None:
        super().__init__()
        self.total: int = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (),
                           kwargs: Optional[dict[str, Any]] = None) -> Any:
        out = func(*args, **(kwargs or {}))
        self.total += cost(func, args, kwargs or {}, out)
        return out


class Meter:
    """An algorithm as the loop sees it, whose predict() and learn() are counted while `on`."""
    def __init__(self, algo: Algorithm) -> None:
        self.algo: Algorithm = algo
        self.counter: Counter = Counter()
        self.on: bool = False

    def predict(self) -> Tensor:
        if not self.on:
            return self.algo.predict()
        with self.counter:
            return self.algo.predict()

    def learn(self, token: Tensor) -> Optional[list[Change]]:
        if not self.on:
            return self.algo.learn(token)
        with self.counter:
            return self.algo.learn(token)

    def cost(self) -> Cost:
        return self.algo.cost()

    def take(self) -> int:
        """The FLOPs counted since the last take."""
        counted, self.counter.total = self.counter.total, 0
        return counted


def decade(block: int) -> tuple[int, int]:
    """The factor of ten a block is in, as a range of blocks: 0 -> (0, 1), 7 -> (1, 10), 345 -> (100, 1000)."""
    if block == 0:
        return 0, 1
    low = 10 ** (len(str(block)) - 1)
    return low, 10 * low


class Sampler:
    """Says which blocks are counted: PER_DECADE in each factor of ten, at random."""
    def __init__(self, per_decade: int = PER_DECADE) -> None:
        self.per_decade: int = per_decade
        self.random = random.SystemRandom()                                # not the run's seed: unknown to the run
        self.chosen: set[int] = set()
        self.until: int = 0                                                # blocks before this have been decided

    def counts(self, block: int) -> bool:
        if block >= self.until:
            low, high = decade(block)                                      # a run carried on starts inside one:
            share = math.ceil(self.per_decade * (high - block) / (high - low))     # its share of what is left
            self.chosen = set(self.random.sample(range(block, high), min(share, high - block)))
            self.until = high
        return block in self.chosen


def estimate(counted: list[tuple[int, int, int]], upto: int, block: int) -> Optional[float]:
    """FLOPs per byte over the first `upto` bytes. counted: (first byte, byte after the last, FLOPs) of each counted
    block. Each factor of ten of the stream is taken at the rate of its own counted blocks and weighted by its bytes;
    one with no counted block yet is left out. None if nothing is counted."""
    flops: dict[int, int] = {}
    seen: dict[int, int] = {}
    for start, end, count in counted:
        if end <= upto:
            low = decade(start // block)[0]
            flops[low], seen[low] = flops.get(low, 0) + count, seen.get(low, 0) + end - start
    spans = {low: min(upto, decade(low)[1] * block) - low * block for low in flops}
    if not spans:
        return None
    return sum(flops[low] / seen[low] * spans[low] for low in spans) / sum(spans.values())

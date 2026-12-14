"""The one loop: hand a stream to a submission a token at a time, and score every prediction before its token is given.

The tokens are the 256 bytes, unless the submission makes more (harness/api.py). For each token the submission
predicts (predict), the harness finds which token comes (harness/vocabulary.py), and the submission is then given it
(learn). It never holds a byte it has yet to predict, so a prediction cannot use its own answer. The harness does the
scoring, so the log is written at exact byte counts (harness/points.py).

What a log line counts, after `bytes` bytes of the stream:

    bits      the length of a code for those bytes: -log2 of the probability the submission gave each token before
              seeing it, among the tokens there were, added up
    flops     the FLOPs spent on them: the FLOPs per byte the submission reports, times the bytes

The harness keeps its own work per token small: it copies each prediction as it is made (so nothing the submission
does later can change it), and works out code lengths a block of bytes at a time. It waits for the device once a
block.

A run that diverges is stopped. A code length that is infinite or not a number can never be made up for: the total
stays so for good. So at the first token with one the loop raises Diverged, having written the log points before it.

Blocks start at multiples of BLOCK bytes of the stream, and a run is carried on only from the end of one. A token
never runs over the end of a block or over a log point. So the code lengths are added up in the same groups whether a
run goes straight through or stops and goes on, and the log is the same to the last digit.
"""
import math
from collections.abc import Callable
from typing import Optional
import torch
import torch.nn.functional as F
from torch import Tensor
from harness.api import Algorithm, Line
from harness.vocabulary import Vocabulary

BLOCK: int = 1024                                                          # bytes scored at a time
VALUES: int = 256                                                          # what a byte may be


def bits(logits: Tensor, y: Tensor) -> Tensor:
    """The code length of each token in y (n,) under logits (n, tokens), in bits: (n,), float64."""
    return F.cross_entropy(logits.double(), y, reduction='none') / math.log(2)


class Diverged(Exception):
    """A token was given a code length that is infinite or not a number. bytes: how many were scored before it."""
    def __init__(self, scored: int) -> None:
        super().__init__(f'the code length of byte {scored + 1} is infinite or not a number')
        self.bytes: int = scored


def run(algo: Algorithm, data: Tensor, points: list[int], write: Callable[[Line], None], done: int = 0,
        total: Optional[Tensor] = None, after_block: Optional[Callable[[int, Tensor], None]] = None,
        before_block: Optional[Callable[[int], None]] = None, vocabulary: Optional[Vocabulary] = None) -> None:
    """Run algo over data, calling write(line) at each log point.

    algo: a submission's algorithm (harness/api.py). data: the stream up to the run's end, a uint8 tensor.
    points: byte counts in rising order; those past the end of data are left out.
    done, total: to carry a run on, the bytes algo has learned already (a multiple of BLOCK) and their bits.
    after_block(done, total): called at the end of every block, where a run may be carried on from.
    Raises Diverged at the first byte whose code length is not a finite number; its block has no after_block.
    before_block(start): called before every block, with the byte it starts at.
    vocabulary: algo's tokens as they stand after `done` bytes, changed as its learn() says; None: the bytes.
    """
    if done % BLOCK:
        raise ValueError(f'a run is carried on from a multiple of {BLOCK} bytes, not {done}')
    table = Vocabulary(VALUES) if vocabulary is None else vocabulary
    flops_per_byte = algo.cost()['flops_per_byte']
    points = [p for p in points if done < p <= len(data)]
    total = torch.zeros((), dtype=torch.float64) if total is None else total
    total = total.to(data.device)                                          # bits so far, kept on the device
    predictions = torch.empty(BLOCK, table.size, dtype=torch.float64, device=data.device)
    names = torch.arange(table.size, device=data.device)                   # a token, as the tensor learn is given
    # The tokens that stand for nothing, which no probability may go to: now, and as each prediction was made.
    missing = torch.ones(table.size, dtype=torch.bool, device=data.device)
    missing[list(table.pieces)] = False
    absent = torch.zeros(BLOCK if table.size > VALUES else 0, table.size, dtype=torch.bool, device=data.device)
    for start in range(done, len(data), BLOCK):
        if before_block is not None:
            before_block(start)
        text = bytes(data[start:start + BLOCK].tolist())
        stops = [p - start for p in points if p - start < len(text)] + [len(text)]   # a token ends at one at most
        ends: list[int] = []                                               # the byte each token ends at
        came: list[int] = []                                               # the tokens
        at, masked = 0, False
        while at < len(text):
            while stops[0] <= at:
                stops.pop(0)
            logits = algo.predict()
            if logits.shape != (table.size,):
                raise ValueError(f'predict must return logits of shape ({table.size},), not {tuple(logits.shape)}')
            predictions[len(ends)].copy_(logits)                           # fixed now, before the token is given
            if masked or len(table.pieces) < table.size:
                absent[len(ends)].copy_(missing)
                masked = True
            token, length = table.match(text, at, stops[0])
            for changed in table.change(algo.learn(names[token])):
                missing[changed] = changed not in table.pieces
            at += length
            ends.append(at)
            came.append(token)
        scores = predictions[:len(ends)]
        if masked:
            scores = scores.masked_fill(absent[:len(ends)], -math.inf)
        per_token = bits(scores, torch.tensor(came, device=data.device))
        finite = torch.isfinite(per_token)
        good = len(ends) if bool(finite.all()) else int((~finite).nonzero()[0])      # tokens before the first bad one
        scored = ends[good - 1] if good else 0                             # and their bytes
        while points and points[0] <= start + scored:
            p = points.pop(0)
            upto = ends.index(p - start) + 1
            write(Line(bytes=p, bits=float(total + per_token[:upto].sum()), flops=flops_per_byte * p))
        if good < len(ends):
            raise Diverged(start + scored)
        total = total + per_token.sum()
        if after_block is not None:
            after_block(start + len(text), total)
